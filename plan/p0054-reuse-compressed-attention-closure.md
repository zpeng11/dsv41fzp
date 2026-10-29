---
id: P0054
title: 建立 CSA2 Reuse 单步注意力、Full 正式选择发布与 layer.2→layer.3 真实权重交接闭环
status: completed
created: 2026-10-29
updated: 2026-10-29
knowledge: updated
docs: [docs/REUSE_COMPRESSED_ATTENTION.md, docs/COMPRESSED_ATTENTION_RUNTIME.md, docs/COMPRESSED_ATTENTION.md, docs/INDEXER.md, docs/SPARSE_ATTENTION.md, docs/ATTENTION_PROJECTION.md, docs/ROPE.md, docs/QUANT.md, docs/MODEL.md, docs/BUILD.md]
bench: []
decisions: [D0011, D0039, D0044, D0045, D0046]
followups: []
---

## 意图

接续已结项的 P0053，让源层 Full 注意力实际产生的共享压缩 KV 与选择结果成为后继 Reuse 层可正式消费的材料。交付从本层已完成 attn_norm 的输入到输出投影的 Reuse 单步注意力、Full 的最小正式选择发布能力，以及 layer.2→layer.3 真实权重接线；新增价值是共享结果交接与新模式消费，不沿逐层增添固定包装的路线扩张。

## 验收

- [x] **契约与决策审议**：[REUSE_COMPRESSED_ATTENTION §1～§4](../docs/REUSE_COMPRESSED_ATTENTION.md)、[Full 正式发布 §6](../docs/COMPRESSED_ATTENTION_RUNTIME.md#6-full-正式选择发布) 与 [D0046](decisions/d0046-reuse-compressed-attention-handoff.md) 已获用户审议，进入独立参照及新增接缝验证；组件数值沿既有契约，不推定官方 GPU 逐位等价。
- [x] **Full 正式选择发布**：参照与生产已交付发布契约 §6 的同次正式结果，非重算、非 trace/工作区接线及联合交付验证成立；生产证据与限定已获用户审议，旧入口/数值/观测语义不变。
- [x] **独立参照与完整消费链**：消费契约 §2～§3 的普通/trace 共核心 Python 编排、Full 正式发布、独立期望及 40 项新增验证已交付；用户已接受证据与覆盖/成本限定，进入生产阶段。不以小尺寸或合成接线外推公开完整形状的实际数值覆盖，限定只归 MODEL §4。
- [x] **共享语义、边界与错误检出**：覆盖空压缩历史、pending 不加入、完成组当步可见、窗口未满/满窗/跨界、超过 top-k 后的共享选择消费，以及 Reuse 当前正式 KV 的后步续接。元数据可检查的位置/长度/可见行数错配、越界槽、非法顺序和存储别名须拒绝；不宣称识别所有伪造来源。有效错槽、漏接压缩分支、混用源层局部 KV 等适用变体须在正确基线同例下完成错误求值并改变最终 hidden，拒绝、崩溃或执行器故障不算数值检出。
- [x] **生产 scalar 与公共消费**：消费契约 §4 与发布契约 §6 的生产入口、公共消费及三配置新增验证已交付；上级对照、源码变体和直接回归的证据与限定已获用户审议。联合预检、容量/存储/尾部、失败与重试、资源/环境按 MODEL §4 实际覆盖登记，不引入跨调用整体事务。
- [x] **layer.2→layer.3 真实贯通**：依消费契约 §5 同快照实际运行 Full 新发布与 Reuse 消费，两层正式材料连续续接，不预造源索引或拼接旧报告；用户已接受工作树真实交接、合成故障门禁及覆盖/成本限定，不称完整双层 Block 或真实模型激活轨迹，独立干净与最终关口保留。
- [x] **增量与成本控制**：继承已审前置证据，只验证新增发布/消费/绑定及实际修改影响的直接回归，不复跑旧全量、旧长验证或已封存同阶段证明。长历史及窗口边界优先合成/私有小尺寸共核心验证；合成与静态审阅稳定后集中运行真实组合，同输入一次参照供普通/trace 和多执行器复用。稳定后在源码外独立干净检出完成 ENV-A Debug/Release/core ASan+UBSan 新增增量及正式真实对照，无 skip、告警或非预期 sanitizer 报告；正式报告须 formal_clean、dirty=false、运行窗口身份稳定，不作性能论断。
- [x] **治理、知识与人工收尾**：草案、契约/决策、参照、生产、真实权重及最终证据/知识充分性分别保留人工关口。实现走本项短命分支，计算/量化提交携带有效 Oracle；合入前严格仓库检查与修改页引用核对通过。最终获准后按 --no-ff 合入，VERSION 仅随合并流程递增 patch，同提交同步 P/STATUS、knowledge 与 followups，不以测试通过或合入代替人工验收。

## 记录

### 范围与依据

- 前置 [P0053](p0053-compressed-attention-runtime-closure.md)、[P0052](p0052-compressed-attention-closure.md) 均已结项，无遗留移交；遵守 [D0039](decisions/d0039-two-layer-forward-composition.md) 非逐层包装路线，D0044/D0045 的旧入口责任不变。官方接线依据为只读 `third_party/reference/inference/model.py:653–661,700–789`；模式/层映射只引用 [MODEL §2.5](../docs/MODEL.md#25-csa2--compressed-sparse-attention-2)，环境只引用 [BUILD §1](../docs/BUILD.md#1-支持环境) ENV-A。
- 获准范围为单 token、ratio-2 Reuse 与最小 Full→Reuse 交接；Full 沿既有 runtime，Reuse 窗口及续接归调用方。只提取必要私有接缝，不新增固定层包装或跨层框架。
- 范围外：Reindex/候选池、其他 ratio、mHC pre/post 与 attn_norm 计算、FFN/MoE、完整 layer.2/3 或固定三层前向、通用跨层调度与共享所有权框架、Reuse 会话运行时、持久化/换出/截断/任意回滚重放、通用 prefill/batch/多序列、生产加载器/新 pack、SIMD/CUDA/多卡及性能优化。P0005、只读镜像及冻结工件不变，不声明 minor 里程碑。
- 知识去向按 [D0011](decisions/d0011-doc-single-source.md)：消费/接口唯一归 [REUSE_COMPRESSED_ATTENTION §1～§4](../docs/REUSE_COMPRESSED_ATTENTION.md)，正式描述符与发布唯一归 [COMPRESSED_ATTENTION_RUNTIME §6](../docs/COMPRESSED_ATTENTION_RUNTIME.md#6-full-正式选择发布)，真实绑定归消费契约 §5；交接互链，不重复旧数值正文。取舍留已审 [D0046](decisions/d0046-reuse-compressed-attention-handoff.md)；实际交付后才登记 MODEL §4 与 BUILD §7，P 只留范围、验收及证据，knowledge 在最终充分性审议前保持 pending。

### 最终证据

- **独立参照（已审）**，ENV-A：正式描述符、Full 发布与 Reuse 普通/trace 共核心、独立期望和 40 个新增方法已交付，覆盖只归 MODEL §4。`scratch/p0054-reference/reference-delivery.json`，SHA-256 `d6b3b587230278e07f2116b8a2c334263004d49976f1afe927fc62e96da1d8aa`；627 源、五稳定窗、九命令/18 日志、53 次方法执行及三路静态审阅随报告；Debug/Release 仅配置/注册，无 C++ 构建或权重读取。
- **参照失败处置**：首窗 37 方法中 28 有效，九方法因错误 trace 字段、故障观测层级及退化样本失败；次窗仅十项中九有效，再补错槽/偏移两项。新增发布连续/失败/路由三项及一次分派单项另补通过。只改测试辅助/专用材料，参照、fixture 和独立正确期望不变；原失败及开发探针随报告，不称最终源码单窗全过或零冗余。dirty=true、非 formal_clean；用户已接受参照及覆盖/成本限定，后续人工关口保留。

- **生产（已审）**，ENV-A：Reuse 公共 scalar、Full 正式发布及同核心 trace、三配置六新增入口与完整形状 zero/shared 两步 smoke 已交付。九条新增 C++ 消费/合同/环境、27 方法共享上级对照及一方法定向补证有效，三类真实源码变体分别改变 selected、hidden、current KV；受影响两旧组件三配置 18 条 C++ 直接回归及 Release 四项选定数值/拒绝通过，未重跑已审参照或旧长证明。`scratch/p0054-production/production-delivery.json`，SHA-256 `963d508565152a7f8872d70b5c5d3ff27c6da9f29686bb26626e08c39dd071ce`；641 源、九稳定窗及一不稳定构建窗、53 顶层命令/106 日志、87 个逐 invocation 原始工件与三变体编译/执行记录随报告。覆盖限定唯一归 MODEL §4，用户已接受生产证据及限定，该阶段未读取真实权重。
- **生产审阅与成本处置**：selected 内容读取早于完整范围预检的问题在集中构建前移至 contents，普通/trace 同核心复核闭合；消费/合同的错误哨兵、无效拒绝样本、失败 workspace 限定、发布尾部及执行器协议/原始字节门禁均定向修正。首个 consumer/contract 增量构建命令全成功但并发 exec 编辑令源码窗不稳定，保留且不作稳定证据，由后续稳定增量重建替代；首次有效 C++/27 方法全部通过后，只补修 publish 非法位置探针并重建 exec/补跑所在拒绝方法，不复跑其他有效数值。五路分域静态审阅及原问题定向复核无剩余阻塞；开发期 13 次未封存新 Python 参照求值、语法/import 探针与传输 EOF 随 disclosure，不称零冗余或最终源码单窗全过。全部仍工作树 dirty=true、非 formal_clean；生产已审，真实权重及最终人工关口保留。

- **checkpoint（已审）**，ENV-A：新增三配置执行器、34 张量绑定及双 wo_a 全量独立转换核验、21 项跨窗有效合成与一次真实五步组合已交付。`scratch/p0054-checkpoint/checkpoint-delivery.json`，SHA-256 `57af51b988f3648c8885728ac5ae666e0e7e2aba7cb573fec277425d870dd5db`；七稳定窗、44 顶层命令/88 日志，合成审计另核 117 probe 原始工件。真实普通/trace 三配置共享一份新组合参照，2,015,817 项比较通过；运行 6262.19 秒为成本记录、非性能结论。完整覆盖限定只归 MODEL §4，入口只归 BUILD §7。
- **checkpoint 失败与成本处置**：首合成窗 21 方法中 13 有效、八方法因运行器向父 Python 传 sanitizer options 而在求值前拒绝；修运行器后仅补八项，六有效。余两项为合成输入 p4 同值及 converted 漂移拖到 oracle_after 才拒；修角色码与双 converted 前置核验后只补两项通过。converted 故障额外消耗一份五步组合，未隐去；最后相同请求缓存委托只静态复核，不重算。三次增量构建均稳定通过，原错误、源码窗、逐调用字节与开发探针披露保留；审阅修正的哨兵/尾部、原始索引位模式、source-only 与测试误报均已定向复核。121 生产、38 参照与 43 冻结工件未改，未重跑已审套件。聚合器首次目录过滤错误仅元数据重试，无数值复跑。全部 dirty=true、非 formal_clean；真实权重、独立干净及最终人工关口保留。

- **独立干净（已审）**，ENV-A：受测 `c40a251`、VERSION `0.1.53`，源码外 detached clone 校验 647 个 tracked blob 的字节/权限与 464 份已审代码/构建材料。三配置新增七入口、编译选项与注册核对、九条 C++ 消费/合同/环境通过；27 项 scalar、21 项 checkpoint 各一次共享三执行器，未复跑已审参照、源码变体或旧组件套件。`scratch/p0054-clean/verified-1793268846050709507/incremental-report.json`，SHA-256 `1fe7e0e39e2890bbc5ccdd07baee7d940b419ea29de3eb5a771b32c90e081655`；35 命令/70 日志、21 运行工件与起止源码身份稳定，无非预期失败/skip/告警/sanitizer 报告，留存范围限定归 MODEL §4。
- **正式真实**：同受测提交一次新公开五步组合共享六模式，34 张量、两份 wo_a 全量核验、2,015,817 项比较通过。`scratch/p0054-clean/verified-1793268846050709507/formal-1793269229615176259/formal-report.json`，SHA-256 `0a2828bda950865ec4126c21efc85b7907d507159a9880152f7a18269ffbe60c`；formal_clean、dirty=false、18 边界稳定。顶层 `final-report-1793269229016057383.json`，SHA-256 `90aa0b9805353e2652b4623788ea4406e539a307295001362ff3977d4d8ff9c3`，累计 37 命令/74 日志，formal 自有两命令（数值及 diff 检查各一）；正式阶段 6219.57 秒仅记成本。运行器结束时间字段、git_sha 复用与合作式中断清理三问题在集中运行前修复；fake 探针及元数据检查增量成本另披露，不作零冗余或性能论断。

- **干净归档审计**：`scratch/p0054-clean/delivery-c40a251/delivery.json`，SHA-256 `101843108e3f6668546e1d78860ee8f15d348ca2bb4514ace325d720830dadae`；增量与 formal 独立审计分别为 `incremental-audit.json`（`b03e64ef1026722c22d238ea706ccd666c8015557a77699e85f85ceeb7a3952c`）和 `formal-audit.json`（`7ab17d8277f4cdefba1318da9d259668ce4f8e2c1c8af6c1b21ff9086fb212f4`）。独立解析六份真实 raw 响应、501 字段实例与全部比较位流无差异，八子进程正常退出且 stderr 空；审计不重算参照、不读实际权重。归档只改 MODEL/P/STATUS，受测实现、契约与 BUILD 入口不变；用户本次已接受最终证据、知识充分性、覆盖/成本限定及合入。

### 评审处置

- 2026-10-29：用户同意 Reuse 单步注意力、Full 正式选择发布与最小 Full→Reuse 共享交接范围，并要求起草 P；登记 draft，草案及后续各阶段人工关口保留。
- 2026-10-29：用户同意本 P 范围并要求按既定文档减负原则继续；转 active，形成消费契约、Full 发布扩展及 D0046 提案，P 改为单源引用，进入契约审议关口。
- 2026-10-29：用户审议通过消费契约、Full 发布扩展及 D0046 并要求继续；D 转 accepted，在 p0054-reuse-compressed-attention-closure 分支进入独立 Python 参照与新增接缝验证，后续人工关口保留。
- 2026-10-29：用户审议通过独立参照、40 项新增验证、五窗定向补证与覆盖/成本限定并要求继续；进入 C++ Reuse scalar、Full 正式发布及新增生产验证，后续人工关口保留。
- 2026-10-29：用户审议通过生产 scalar、三配置新增验证、上级对照/源码变体、直接回归与覆盖/成本限定并要求继续；进入 layer.2→layer.3 checkpoint 合成绑定及真实权重交接，后续人工关口保留。

- 2026-10-29：用户审议通过 checkpoint 合成、工作树真实五步三配置六模式、证据审计及覆盖/成本限定并要求继续；封存已审实现，进入独立干净三配置新增增量与正式真实对照，最终人工关口保留。

- 2026-10-29：用户最终审议同意独立干净三配置、formal_clean 真实六模式、独立审计、覆盖/成本限定及知识处置并要求继续；按 --no-ff 合入 main，在同一合并提交同步 P/STATUS 结项与 patch+1，不重复已审数值验证。

### 提交

- `c40a251` — 封存已审参照、Reuse scalar、Full 正式发布与 layer.2→layer.3 checkpoint 交接及契约/治理登记，携带有效 Oracle，为独立干净受测提交。
- `053bb21` — 仅回填 MODEL/P/STATUS 的独立干净三配置、正式真实对照及审计证据，受测代码不变。
- 本次 `Merge P0054` — --no-ff 合入 main，完成最终批准、知识处置及结项；VERSION 从 0.1.53 递增至 0.1.54，相对已审分支仅 VERSION 与 P/STATUS 簿记变化。

## 收尾

- 验收或停止依据：用户本次最终审议同意；消费/发布契约与 D0046、独立参照、生产 scalar、layer.2→layer.3 checkpoint、c40a251 的独立干净三配置及 formal_clean 真实六模式均已到位，证据审计与知识复核无剩余阻塞。合入不改变受测实现，不重跑已审数值验证；覆盖限定归 MODEL §4。
- 知识处置：updated；消费/接口与真实绑定唯一归 [REUSE_COMPRESSED_ATTENTION](../docs/REUSE_COMPRESSED_ATTENTION.md)，Full 正式发布归 [COMPRESSED_ATTENTION_RUNTIME §6](../docs/COMPRESSED_ATTENTION_RUNTIME.md#6-full-正式选择发布)，理由留 [D0046](decisions/d0046-reuse-compressed-attention-handoff.md)，覆盖归 [MODEL §4](../docs/MODEL.md#4-精确性链条)，运行归 [BUILD §7](../docs/BUILD.md#7-测试清单)。用户本次接受知识充分性及处置，旧组件规则仍留原契约，不新增重复正文。
- 剩余义务：无本项遗留或移交，followups 为空，未接收前项遗留。Reindex/候选池、其他 ratio、完整层/模型、通用共享调度与所有权框架、Reuse 会话、持久化/换出/截断/回滚重放、生产加载器及 GPU/性能均为范围外方向，不作为本项欠账；P0005 保持不变。
