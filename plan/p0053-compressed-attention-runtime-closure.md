---
id: P0053
title: 建立单序列 ratio-2 Full 压缩注意力的显式跨步状态、生产 scalar 与 layer.2 真实权重闭环
status: completed
created: 2026-10-28
updated: 2026-10-29
knowledge: updated
docs: [docs/COMPRESSED_ATTENTION_RUNTIME.md, docs/COMPRESSED_ATTENTION.md, docs/COMPRESSOR.md, docs/COMPRESSED_KV.md, docs/INDEXER.md, docs/MODEL.md, docs/BUILD.md]
bench: []
decisions: [D0011, D0039, D0041, D0042, D0043, D0044, D0045]
followups: []
---

## 意图

接续已结项的 P0052，把调用方自行准备每步历史快照的组合，推进为能够连续消费 token、维护必要状态并保证单步失败不提交的最小生产入口。同一 P 交付独立 Python 编排参照、C++ scalar 与 layer.2 真实权重贯通；数值阶段复用既有验证链，新增价值是跨调用状态、历史可见性、窗口滚动与整体提交，而非增加固定层包装或通用缓存系统。

## 验收

- [x] **状态与步进契约审议**：[COMPRESSED_ATTENTION_RUNTIME §1～§4](../docs/COMPRESSED_ATTENTION_RUNTIME.md) 与 [D0045](decisions/d0045-compressed-attention-runtime-state.md) 已获用户审议，进入独立参照及新增接缝验证；组件数值只引用原契约，不扩大旧成功域或据 CPU 契约推定官方 GPU 逐位等价。
- [x] **独立参照与连续接线**：新契约 §2～§3 的普通/trace 共核心参照、独立期望及 34 项新增验证已交付，证据与限定见下、覆盖归 MODEL §4；用户本次审议通过参照及覆盖限定，进入生产阶段。
- [x] **可见性、边界与错误检出**：覆盖空历史、pending 不加入、完成组当步可见、双路同槽同序、当前正式 KV 供后步消费、窗口未满/首次淘汰/跨界，以及压缩历史越过 top-k 后的选择与消费。长序列边界优先用私有小尺寸共核心及合成材料，公开入口保持完整模型形状。漏追加、错槽/乱序、窗口不滚动等适用变体须实际改变 hidden 或后续正式状态；拒绝、崩溃或执行器故障不算数值检出。
- [x] **生产入口与单步提交**：新契约 §4 的公共 C++ scalar、公共消费及同核心观测成立。验证容量不足、位置/相位/历史错误及上游已完成而下游运行失败时，状态、双路历史、窗口与正式输出不变；修正失败原因后的同输入重试与无失败路径等价。按契约验证联合预检、存储别名/溢出、尾部保护、资源与环境，不把测试循环直接提升为生产 API。
- [x] **layer.2 新入口真实贯通**：依新契约 §5 从空状态经本项新参照和新生产入口实际连续步进，逐步核对状态、双路行、窗口、必要接缝与正式输出。不以 P0052 的数值结果替代本项运行证据；核对载荷身份与故障门禁，不称真实模型激活或完整模型轨迹。
- [x] **新增增量与成本控制**：继承已审前置证据，不复跑旧全量、旧长验证或已封存同阶段证明；仅验证新入口及实际修改影响的直接回归。稳定后在源码外独立干净检出完成 ENV-A Debug/Release/core ASan+UBSan 新增增量及正式真实对照，无 skip、告警或非预期 sanitizer 报告；正式报告须 formal_clean、dirty=false、运行窗口身份稳定。同输入的一次新编排参照供普通/trace 和多执行器复用，合成验证及静态审阅稳定后集中运行真实组合，不重复昂贵上游步进，不作性能论断。
- [x] **治理、知识与人工收尾**：草案、契约/决策、参照、生产、真实权重及最终证据/知识充分性分别保留人工关口；实现走本项短命分支，计算/量化提交携带有效 Oracle，合入前严格仓库检查及修改页引用核对通过。获准后按 --no-ff 合入，VERSION 仅随合并流程递增 patch，同提交同步 P/STATUS、knowledge 与 followups；不以测试通过或合入代替人工验收。

## 记录

### 范围与依据

- 直接前置为 [P0052](p0052-compressed-attention-closure.md)，状态、双路行及检索分别沿用已结项的 [P0049](p0049-compressor-closure.md)、[P0050](p0050-compressed-kv-closure.md)、[P0051](p0051-full-indexer-closure.md)，不接收前项遗留。现有快照入口的责任边界见 [COMPRESSED_ATTENTION §1](../docs/COMPRESSED_ATTENTION.md#1-输入历史与正式结果)，既有测试侧串接见其 §5；遵守 [D0039](decisions/d0039-two-layer-forward-composition.md) 的非逐层包装边界。
- 获准范围为最小有状态 Full 压缩注意力编排。状态/容量责任唯一归 [COMPRESSED_ATTENTION_RUNTIME §1、§4](../docs/COMPRESSED_ATTENTION_RUNTIME.md)，步进及提交归 §2，参照归 §3，真实绑定归 §5；取舍留 [D0045](decisions/d0045-compressed-attention-runtime-state.md)，契约与决策均已获审议。模型常量唯一引用 [MODEL](../docs/MODEL.md)，环境限 [BUILD §1](../docs/BUILD.md#1-支持环境) ENV-A。
- 范围外：mHC pre/post、attn_norm、FFN/MoE、完整 layer.2 或固定三层包装，其他 ratio/模式、候选池/Reindex/Reuse、跨层共享调度、通用 prefill/batch/多序列，持久化、换出、压缩历史截断、任意回滚/重放及会话管理，生产加载器/新 pack、SIMD/CUDA/多卡与性能优化。P0005、旧 oracle/公开语义、只读镜像及冻结工件不变，不声明 minor 里程碑。
- D0011 路由：新增状态/提交契约只在 COMPRESSED_ATTENTION_RUNTIME 维护，理由只留 D0045，旧组件规则保留原文；P 只留范围、验收及证据。MODEL §4 与 BUILD §7 按实际交付登记覆盖与入口，STATUS 只记状态；人工知识审议及归档处置见下述收尾记录。

### 最终证据

- **参照（已审）**，ENV-A：普通/trace 共核心编排、独立组件期望及 34 项新增验证已交付；真实数值为小尺寸连续链与合成窗口/top-k 边界，公开完整形状仅路由，覆盖限定归 MODEL §4。`scratch/p0053-reference/reference-delivery.json`，SHA-256 `e33fe703f43c734d111a8107c1a4dd2664e496066b5e4ecb57a77f3338ef3bd8`；603 源、两稳定窗、6 命令及原始日志/工件身份随报告，Debug/Release 仅配置与注册核对，无 C++ build 或权重读取。参照与独立期望/测试两路静态审阅无剩余阻塞。
- **失败与成本处置**：首窗 34 项中 29 项通过，深层 role 替换、Decimal 静态绑定及错历史 hidden 同值导致五项失败；只修测试辅助与错误样本/完整行替换，参照及正确期望链未改，第二窗仅补五项全部通过。已有效项及前置套件不重跑，不称最终源码单窗全过；开发期额外零载荷探针、两次公开形状误用及未独立落日志事项见报告 disclosure，不称零冗余。全部证据 dirty=true、非 formal_clean，用户本次已接受参照、证据及覆盖限定，后续人工关口保留。

- **生产（已审）**，ENV-A：公共完整模型空状态两步消费、单步事务/环境及源码外 Debug/Release/core ASan+UBSan 新增六入口有效；三配置 C++ 消费/合同/环境共九命令、20 项共享上级参照对照及三类真实源码变体闭合。受影响四组件三配置 C++ 直接回归 36 命令与 Release 选定数值/拒绝八项有效，旧参照/公开语义及预算不变。`scratch/p0053-production/production-delivery.json`，SHA-256 `dfcbb83afc7a5e470afd5ebc486872746c81c5715309262fd8db5c73f832bd4b`；614 源、85 命令、十稳定窗、原始日志/工件身份及四路静态审阅随报告，覆盖限定唯一归 MODEL §4；同目录 `audit-summary.json` 只读归档审计核对计数、失败处置及人工关口无阻塞。无剩余编译告警、skip 或非预期 sanitizer 报告，不读取真实权重。
- **生产失败与成本处置**：初始执行器函数头误替换及 KV 未用 helper 告警已修，仅增量重建受影响对象；首轮偶步被双路 metadata 奇位置约束误拒，私有低预算亦被 Compressor metadata 拒绝，改最小运行时预检/预算映射后新 C++ 九命令通过。scalar 原窗保留 15 项，仅补受影响五项全部通过；此前有效的大历史/宽行及直接回归不重复，非法极限地址 span 在有效合同前移除，仅保留安全元数据探针。不称最终源码单窗全过或零冗余；开发 syntax-only 探针披露随报告，全部仍 production_worktree、dirty=true、非 formal_clean；用户已接受生产证据与覆盖限定，不替代后续独立干净或最终人工关口。

- **真实权重（已审）**，ENV-A：新 checkpoint 工具及测试执行器实际调用跨步入口；十七项合成、三配置构建/选项/注册及一次 layer.2 五步参照共享六模式全部有效。同快照二十一张量、wo_a 全量独立核验；逐步完整有效状态、正式输出及最小 trace 共比较 261,666 元素。`scratch/p0053-checkpoint/checkpoint-delivery.json`，SHA-256 `3ca1ecf54d21d8cbada220cbcf2a5a557a7ee853b25120b1c09aed18174965d9`；10 稳定窗、54 顶层构建/合成命令及单次真实窗，原始子进程/源码/工件身份、三路静态审阅及独立归档核对随报告。覆盖限定只归 MODEL §4，不称真实模型激活、完整模型轨迹或性能。
- **真实阶段失败与成本处置**：首轮合成十三项中三项依赖共享成功链，因执行器 staging 哨兵未初始化而误报尾部失败，修测试执行器后仅补三项；后续静态门禁加强仅补受影响或新增项，未改生产库/参照或旧工具。source-only helper、实际输入工件变异、状态描述符、实际参数只读及序列 digest 等审阅问题均已修复核验；原失败、开发传输中断及定向成本披露随报告。合成有效证据跨窗，非最终源码单窗全过；真实窗一次参照、身份稳定、dirty=true，全部仍工作树非正式证据，独立干净与最终人工关口保留。

- **独立干净（已审）**，ENV-A：受测 `ac81be3`、VERSION `0.1.52`，独立 detached clone 核对全部 617 个 tracked blob 字节/权限及已审 437 份代码/构建材料；Debug/Release/core ASan+UBSan 新增七入口、编译选项和注册核对通过，C++ 消费/合同/环境逐配置执行，20 项 scalar 与 17 项 checkpoint 各一次共享三执行器。`scratch/p0053-clean/verified-1793210578850987388/report.json`，SHA-256 `ea2216bf05103fd1700aa9d9c9fb93e59fdf89756cf9db09a17768ac55d316b1`；34 命令/68 日志、21 工件及起止源码稳定，无告警/skip/非预期 sanitizer 报告。一次正式五步参照供六模式，21 张量、一次 wo_a 转换/全量核验及 261,666 元素匹配；同目录 `formal-compressed-attention-runtime.json`，SHA-256 `0867a78c555b3f6e667ce17f4f56d1025f30bed5ebaccd8c4ca5cb88ad995bda`，formal_clean、dirty=false、16 边界稳定，17 个 progress 事件带时间戳。不重跑已审独立参照、源码变体或旧组件套件；本次最终人工审议已接受证据、知识充分性及合入。
- **干净归档审计**：同目录 `audit-summary.json`，SHA-256 `cab11812b4cf13593a129ddbb4964d26fc2871e94a2e537c82079cfefc9fcbcd`，独立标准库解析 raw 协议/请求及逐字段位序列摘要，核对 formal 身份、共享期望、17 项合成原始进程及工件连续性；`scratch/p0053-clean/final-review.json`，SHA-256 `ec1ffaf4e22a31f09378ea9c4a9b0d4875480b1bfdb6327c53066971d4915379`，独立只读审阅补核证据与知识路由，无剩余阻塞，不重建、不重跑数值或读取真实权重。归档只改 MODEL/P/STATUS，受测实现、契约及运行入口不变。

### 评审处置

- 2026-10-28：用户同意最小有状态 Full 压缩注意力步进范围，确认旧 P 已关闭并要求起草新 P；核对 P0052 已 completed 后登记本项 draft，草案及后续各阶段人工关口保留。
- 2026-10-28：用户审议通过草案并要求按已接受的文档减负原则继续；转 active，形成 COMPRESSED_ATTENTION_RUNTIME 与 D0045 提案，P 改为单源引用，进入契约审议关口。
- 2026-10-28：用户审议通过状态契约及 D0045 并要求继续；D 转 accepted，在 p0053-compressed-attention-runtime-closure 分支进入独立 Python 编排参照及新增接缝验证，后续各阶段人工关口保留。
- 2026-10-28：用户审议通过独立参照、34 项新增验证、两窗定向补证与覆盖/成本限定并要求继续；进入 C++ scalar、公共消费及新增生产验证，生产、真实权重与最终人工关口保留。

- 2026-10-29：用户审议通过生产 scalar、三配置新增验证、20 项共享对照、三类源码变体及直接回归的证据与限定并要求继续；进入 layer.2 新入口 checkpoint 合成绑定及真实权重贯通，真实权重、独立干净与最终人工关口保留。

- 2026-10-29：用户审议通过 layer.2 新入口 checkpoint、十七项合成、工作树三配置真实六模式、归档审计及覆盖/成本限定并要求继续；封存已审实现，进入独立干净三配置新增增量与正式真实对照，最终人工关口保留。

- 2026-10-29：用户最终审议通过独立干净三配置、formal_clean 真实证据、归档审计、覆盖/成本限定及知识处置并要求继续；按 --no-ff 合入 main，在同一合并提交同步 P/STATUS 结项与 patch+1，不重复数值验证。

### 提交

- `ac81be3` — 封存已审参照、生产 scalar、layer.2 跨步入口真实贯通及契约/治理登记；携带有效 Oracle，独立干净受测提交。
- `b44a8a8` — 归档独立干净三配置、正式跨步真实对照及审计证据，受测实现不变。
- 本次 `Merge P0053` — --no-ff 合入 main，完成最终批准、知识处置及结项；VERSION 从 0.1.52 递增至 0.1.53，相对已审分支仅 VERSION 与 P/STATUS 簿记变化。

## 收尾

- 验收或停止依据：用户本次最终审议通过；状态契约与 D0045、独立参照、生产 scalar、layer.2 跨步入口真实贯通、ac81be3 的独立干净三配置及 formal_clean 真实六模式已到位，机械检查、证据审计与知识复核无剩余阻塞。合入不改变受测实现，不重跑已审数值验证；覆盖限定归 MODEL §4。
- 知识处置：updated；状态/提交契约唯一归 [COMPRESSED_ATTENTION_RUNTIME](../docs/COMPRESSED_ATTENTION_RUNTIME.md)，理由归 [D0045](decisions/d0045-compressed-attention-runtime-state.md)，覆盖归 [MODEL §4](../docs/MODEL.md#4-精确性链条)，运行归 [BUILD §7](../docs/BUILD.md#7-测试清单)。用户本次接受知识充分性及处置，旧组件规则仍留原契约，不新增重复正文。
- 剩余义务：无本项遗留或移交，followups 为空，未接收前项遗留。持久化/换出、压缩历史截断、任意回滚/重放、会话管理、其他 ratio/模式、候选池/Reindex/Reuse、跨层共享、完整层/模型及 GPU/性能均为范围外方向，不作为本项欠账；P0005 保持不变。
