---
id: P0052
title: 建立显式双路历史快照上的单 token Full 压缩注意力参照、生产 scalar 与 layer.2 真实权重闭环
status: completed
created: 2026-10-28
updated: 2026-10-28
knowledge: updated
docs: [docs/COMPRESSED_ATTENTION.md, docs/INDEXER.md, docs/COMPRESSED_KV.md, docs/COMPRESSOR.md, docs/SWA_ATTENTION.md, docs/SPARSE_ATTENTION.md, docs/ATTENTION_PROJECTION.md, docs/ROPE.md, docs/ACTQUANT.md, docs/QUANT.md, docs/MODEL.md, docs/BUILD.md]
bench: []
decisions: [D0011, D0039, D0042, D0043, D0044]
followups: []
---

## 意图

接续已结项的 P0050/P0051，让 Full Indexer 选出的压缩槽实际参与主注意力并影响输出，而非继续增加固定层包装。在调用方提供的 SWA 与双路压缩历史快照上，建立从已完成 attn_norm 的当前 token 输入到完整输出投影结果的单步组合；同一 P 交付独立 Python 参照、生产 C++ scalar 与 layer.2 真实权重贯通。成功不推定持久缓存、有状态 CSA2 运行时或完整层成立。

## 验收

- [x] **组合契约审议**：[COMPRESSED_ATTENTION §1～§4](../docs/COMPRESSED_ATTENTION.md) 与 [D0044](decisions/d0044-compressed-attention-composition.md) 已获用户审议通过，进入独立参照及新增接缝验证阶段；组件规则只引用原文，不由 CPU 契约推定官方 GPU 逐位等价。
- [x] **独立组合参照与同源接线**：COMPRESSED_ATTENTION §2～§3 的普通/trace 共核心参照、独立期望及 34 项新增验证已交付，证据与限定见下、覆盖归 MODEL §4；用户本次审议通过参照及覆盖限定，进入生产阶段。
- [x] **候选与错误检出**：覆盖空压缩历史、pending 组不加入、完成组当步可见、窗口未满/满窗及跨窗口边界，并以合成历史验证超过 top-k 后的实际选择与消费。核对裸槽号到主 KV 行的映射、候选顺序、正式无效槽及块补位；同集合不同顺序不自动视为等价。针对 qr 串线、错槽/偏移、两路历史错配、漏接压缩分支、当前局部 KV 回写或旋转接线错误，适用变体须在正确基线同例下完成错误求值并产生阶段或输出差异；至少证明压缩分支的错误会改变最终 hidden，拒绝、崩溃或执行器故障不算数值检出。
- [x] **生产与整体交付**：COMPRESSED_ATTENTION §4 的完整模型 C++ scalar、公共消费及同核心观测已交付；工作树三配置新增六入口、20 项共享对照及六类实际源码变体有效通过，联合边界/资源/环境与覆盖限定见 MODEL §4。用户本次审议通过生产实现、证据及限定，进入真实权重阶段。
- [x] **layer.2 真实贯通**：COMPRESSED_ATTENTION §5 的同快照绑定、上游正式产物与新组合实际贯通、当前 KV 续接及故障门禁已交付；用户本次审议通过工作树三配置六模式、证据/成本与覆盖限定，进入独立干净验收，不称真实模型激活或完整模型轨迹。
- [x] **增量复现与成本控制**：继承全部已审前置证据，不重跑旧全量、旧长验证或已封存同阶段证明；只验证本项新增组合/绑定及实际修改影响的直接回归。实现稳定后，在源码外独立干净检出完成 ENV-A 的 Debug/Release/core ASan+UBSan 新增增量及正式真实对照，无 skip、告警或非预期 sanitizer 报告；正式报告须 formal_clean、dirty=false、运行窗口身份稳定。同输入的一次新组合参照供普通/trace 和多执行器复用，真实组合在合成验证及静态审阅稳定后集中运行；大历史截断优先合成验证，不重复昂贵真实上游步进，不作性能论断。
- [x] **治理、知识与人工收尾**：实现走本项短命分支，计算/量化提交携带有效 Oracle，合入前完成严格仓库检查与修改页引用核对。契约、参照、生产、真实权重及最终证据/知识充分性分别保留人工关口；获准后按 --no-ff 合入，VERSION 仅随合并流程递增 patch，同提交同步 P/STATUS、knowledge 与 followups。新增事实按 D0011 单源归档，不以测试通过或合入代替人工验收。

## 记录

### 范围与依据

- 直接前置为 [P0050](p0050-compressed-kv-closure.md)、[P0051](p0051-full-indexer-closure.md)，均已结项，无遗留移交；上游状态沿用 [P0049](p0049-compressor-closure.md)。投影、旋转、局部 KV 回写和稀疏归约复用 [P0042](p0042-swa-attention-closure.md) 所依赖的既有组件，遵守 [D0039](decisions/d0039-two-layer-forward-composition.md) 的非逐层包装边界。模型常量唯一引用 [MODEL](../docs/MODEL.md)，环境限 [BUILD §1](../docs/BUILD.md#1-支持环境) ENV-A。
- 获准范围为显式双路历史上的单 token Full 压缩注意力主体。输入/历史责任、完整组合及正式结果唯一归 [COMPRESSED_ATTENTION §1～§2](../docs/COMPRESSED_ATTENTION.md#1-输入历史与正式结果)，接口/存储归 §3～§4，真实绑定归 §5；取舍留 [D0044](decisions/d0044-compressed-attention-composition.md)，均已获契约审议。Compressor 状态推进和历史追加不纳入生产入口，保持单次快照计算边界。
- 范围外：mHC pre/post、attn_norm、FFN/MoE、完整 layer.2 或固定三层包装，持久缓存/会话生命周期与重放、跨步回滚，候选池/Reindex/Reuse、跨层共享调度，任意 ratio、通用 prefill/batch，生产加载器/新 pack、SIMD/CUDA/多卡及性能优化。P0005、旧 oracle/公开语义、只读镜像及冻结工件不变，不声明 minor 里程碑。
- D0011 路由：新增契约只在 COMPRESSED_ATTENTION 维护，理由只留 D0044，P 仅引用契约并保留验收方法。MODEL §4 与 BUILD §7 按实际交付登记参照、生产与 checkpoint 的覆盖/运行入口；阶段验收见下述记录，STATUS 只记状态。

### 最终证据

- **参照（已审）**，ENV-A：34 项新增验证有效；完整窗后只修两个测试盲点并补对应两项，实现/独立期望未改，三类压缩分支错误改变 hidden。`scratch/p0052-reference/reference-delivery.json`，SHA-256 `cc909bb27a4a3323bc247f001418c3debc4237bde43837131289a4257bc1a01b`；387 源、两原始窗/日志、审阅及开发披露随报告，最终只读审计无阻塞。仅新增参照、Debug/Release 配置登记，无 C++ 构建/真实权重；用户已接受覆盖及成本限定，非 formal_clean，不重跑。
- **生产（已审）**，ENV-A：源码外 Debug/Release/core ASan+UBSan 新增六入口有效；三配置公共消费/合同/环境共九命令、20 项多执行器共享参照对照、六类实际源码变体均成立。受影响投影/RoPE 三配置 C++ 直接回归及 Release 选定数值/拒绝回归通过；既有参照、公开语义与预算不变。`scratch/p0052-production/production-delivery.json`，SHA-256 `abcc50252e03ae81d4a1f8121952f8458083e3c3a490ec053dcbbd3156cd924b`；396 源、80 命令、原始五窗/日志与工件身份、四路独立审阅及开发失败记录随报告。各有效窗源码稳定，窗间仅测试/驱动修复，生产实现未改；同目录 `audit-summary.json` 最终只读审计无阻塞。严格机械检查 E=0/W=0/I=0，409 条本地链接/锚点有效；覆盖限定唯一归 MODEL §4。
- **生产失败与成本处置**：外部 range 异常类型误断、p129 历史行数断言及成功域/故障证据门禁已修，保留失败窗；成功 C++ 阶段复用，驱动修复后仅重跑新增 scalar。原 N2 两行置换只改 candidates 未改 hidden，不计该项检出；改为固定错误主行后，只补该类及未到达的 offset，前四类（含 N513 qr 误接选槽）不重跑。无 skip、告警或非预期 sanitizer 报告；不跑旧全量/旧长证明、不读 checkpoint。初始开发编译/轻例存在重复及失败，不称零冗余或最终源码单窗全过；整体仍 production_worktree、dirty=true、非 formal_clean。

- **checkpoint（已审）**，ENV-A：新增执行器三配置构建/编译选项、注册 argv/environment 核对通过；15 项合成跨稳定窗口有效闭合，13 项原窗保留、两项测试期望修复后只补两项，进度回调再补既有多执行器一项，合计 18 次 case 执行而非最终源码单窗全过。layer.2 同快照 21 张量，wo_a 一次转换/全量核验，五步新参照供三配置六模式复用；正式上游产物、接缝及 hidden/current 共 2,252,487 元素匹配，无 skip、告警或非预期 sanitizer 报告。`scratch/p0052-checkpoint/checkpoint-delivery.json`，SHA-256 `0c665c36de702552b09c5a27cfc1bddf4089058f6070aa32d80b1fb1358be428`；421 源、22 命令、原始五窗、工件身份与三路静态审阅随报告，覆盖限定归 MODEL §4。
- **checkpoint 失败与成本**：原合成失败为测试字节拼接和主 Q 字节数误断，生产/执行器未改；首真实尝试已读/哈希 21 张量，约 14.753 秒后于转换前因进度回调适配失败，converter/oracle 均未调用。工具只改回调接线，经既有用例定向补证后，一次完成真实五步；成功窗口 launcher 实测 3,186.171 秒，不是引擎性能。原失败及开发重复/未独立落日志的轻探针如实披露，不称零冗余。全部新证据 dirty=true、非 formal_clean；不重跑已审旧套件/旧长证明，该工作树证据不替代下述独立干净验收。

- **独立干净（已审）**，ENV-A：受测 `185a720`、VERSION `0.1.51`，独立 detached clone 核对全部 597 个 tracked blob 字节/权限及已审 421 源；三配置新增七入口、编译选项和注册核对通过，C++ 消费/合同/环境逐配置执行，20 项 scalar 与 15 项 checkpoint 各一次共享三执行器。`scratch/p0052-clean/verified-1793184732690016494/report.json`，SHA-256 `463fcdbb98957566f00b82b1d44b2d038b8171a5d97eec4814c0a76554c794e3`；34 命令/68 日志、21 工件及起止源码稳定，无告警/skip/非预期 sanitizer 报告。一次正式五步参照供六模式，21 张量、一次 wo_a 转换/全量核验及 2,252,487 元素匹配；同目录 `formal-compressed-attention.json`，SHA-256 `77b386efb77557c798ffc522a472966e11b8836e693c26b039ec0eec61eac230`，formal_clean、dirty=false、16 边界稳定，progress 单列摘要。正式命令实测 3,203.644 秒，非性能论断；不重跑已审参照、源码变体或旧组件套件，本次最终人工审议已接受证据、知识充分性及合入。
- **干净归档审计**：同目录 `audit-summary-1793189024977109760.json`，SHA-256 `fe56b8f5016ec572465c1772996520f419b18df8dfbeb9014ec91e0dbb36fcb2`，独立解析 raw 协议/请求及 360 字段，身份与跨窗产物核对通过。前三次仅归档审计因脚本误判 CMake skipped、跨窗阶段及 argv 漏项失败，修后第四次通过，原失败摘要/日志保留；progress 文本无逐事件绝对时间戳，限制如实记录。未重跑构建、数值或权重读取，不将审计重试称零冗余；归档只改 MODEL/P/STATUS，受测实现及契约不变。

### 评审处置

- 2026-10-28：用户同意显式历史上的单 token Full 压缩注意力组合范围并要求起草 P；登记 draft，后续契约及各阶段人工关口保留。
- 2026-10-28：用户审议通过 P 草案并要求按既定文档减负原则继续；转 active，形成 COMPRESSED_ATTENTION 与 D0044 提案，按 D0011 将契约细节从 P 改为单源引用，进入契约审议关口。
- 2026-10-28：用户审议通过组合契约与 D0044 并要求继续；D 转 accepted，在 p0052-compressed-attention-closure 分支进入独立 Python 参照及新增接缝验证，后续人工关口保留。
- 2026-10-28：用户审议通过独立参照、34 项新增验证、两窗定向补证与覆盖限定并要求继续；进入 C++ scalar、公共消费及新增生产验证，生产、真实权重与最终人工关口保留。
- 2026-10-28：用户审议通过生产 scalar、工作树三配置新增增量、20 项共享对照、六类实际源码变体及证据/成本限定并要求继续；进入 layer.2 同快照真实绑定及贯通验证，真实权重与最终人工关口保留。

- 2026-10-28：用户审议通过 layer.2 checkpoint 实现、工作树三配置六模式、证据审计及成本/覆盖限定并要求继续；封存已审实现，进入独立干净三配置新增增量与正式真实对照，最终人工关口保留。

- 2026-10-28：用户最终审议同意独立干净三配置、formal_clean 真实证据、归档审计、成本/覆盖限定及知识处置并要求继续；按 --no-ff 合入 main，在同一合并提交同步 P/STATUS 结项与 patch+1，不重复数值验证。

### 提交

- `185a720` — 封存已审参照、生产 scalar、layer.2 二十一张量贯通及契约/治理登记；携带有效 Oracle，独立干净受测提交。
- `a09e46b` — 归档独立干净三配置、正式真实对照及审计证据，受测实现不变。
- 本次 `Merge P0052` — --no-ff 合入 main，完成最终批准、知识处置及结项；VERSION 从 0.1.51 递增至 0.1.52，相对已审分支仅 VERSION 与 P/STATUS 簿记变化。

## 收尾

- 验收或停止依据：用户本次最终审议通过；契约、参照、生产、layer.2 二十一张量贯通、185a720 的独立干净三配置及 formal_clean 真实六模式已到位，机械检查、证据审计与文档复核无剩余阻塞。合入不改变受测实现，不重跑已审数值验证；覆盖限定归 MODEL §4。
- 知识处置：updated；组合契约唯一归 [COMPRESSED_ATTENTION](../docs/COMPRESSED_ATTENTION.md)，理由归 [D0044](decisions/d0044-compressed-attention-composition.md)，覆盖归 [MODEL §4](../docs/MODEL.md#4-精确性链条)，运行归 [BUILD §7](../docs/BUILD.md#7-测试清单)。用户本次接受知识充分性及处置，不新增重复正文。
- 剩余义务：无本项遗留或移交，followups 为空，未接收前项遗留。持久缓存/会话、跨步事务、候选池/Reindex/Reuse、完整层/模型及 GPU/性能优化均为范围外方向，不作为本项欠账；P0005 保持不变。
