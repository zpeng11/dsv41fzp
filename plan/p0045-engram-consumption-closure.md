---
id: P0045
title: 建立显式行号输入上的 layer.1 单 token Engram 消费参照、生产 scalar 与真实权重闭环
status: completed
created: 2026-10-25
updated: 2026-10-25
knowledge: updated
docs: [docs/ENGRAM.md, docs/MODEL.md, docs/QUANT.md, docs/COMPUTE.md, docs/MHC.md, docs/ROUTER.md, docs/SPARSE_ATTENTION.md, docs/BUILD.md]
bench: []
decisions: [D0011, D0037]
followups: []
---

## 意图

接续 P0044 的首层完整纯 SWA Block 闭环，补齐 layer.1 在 Block 前尚缺的 Engram 消费组件。交付显式有序行材料与残差上的独立参照、同契约生产 scalar 及固定层真实权重证据；不把真实表行等同于 token 选择，不扩成 layer.1 完整 Block 或有状态引擎。

## 验收

- [x] **前置与消费契约审议**：继承既有组件证据，不重跑前置验收。[ENGRAM](../docs/ENGRAM.md) 与 [D0037](decisions/d0037-engram-consumption.md) 已获人工批准。
- [x] **独立消费参照**：交付 ENGRAM §2～§3 的普通/trace 共核心参照与独立期望，新增验证综合 30 项通过，已获人工批准。
- [x] **数值边界与错误检出**：行序/scale、拆分、逐副本归一化、q/k、归约舍入、带符号开方/clamp/sigmoid、广播与末端转换按已审契约验证；错误计算须完成求值并对同例正确基线产生阶段或结果差异。参照、生产及正式证据覆盖和限定见下，不修改旧 oracle，不以拒绝代替数值检出。
- [x] **生产入口与同核心观测**：交付 ENGRAM §4 的生产 scalar、构建与公共消费者，直接对照上一级参照；生产及工作树证据已获人工批准。
- [x] **预检、存储与资源**：联合预检、别名/尾部、外部拒绝零修改、运行/认证失败不交付、统一提交及资源/环境保证已获审议，并经独立干净复现；不外推未测拒绝类穷举。
- [x] **固定层真实权重消费**：完成 ENGRAM §5 的实际字节绑定及完整真实消费，结果和全部约定接缝对照一次新参照；formal_clean 正式证据见下，最终证据接受仍保留人工关口。
- [x] **增量复现与成本控制**：已提交独立干净检出、源码外完成三配置新增增量与正式真实消费，无 skip、告警或非预期 sanitizer 报告。不跑旧全量/旧昂贵验收、不扩大 scope，不设性能门槛；合成驱动的冗余 ASan 调用如实记录。
- [x] **治理、知识与人工收尾**：实现经本项分支及有效 Oracle 提交，严格仓库/差异/引用检查通过；唯一契约、理由、覆盖与运行路由已归档。用户本次最终审议通过正式证据与知识处置，据此结项并同步 knowledge updated、followups 与 STATUS，不以阶段合入替代人工批准。

## 记录

### 范围与依据

- 承接 [P0044](p0044-swa-block-closure.md)，无遗留移交；组件前置为 [P0011](p0011-quant-dequant-scalar.md)、[P0038](p0038-attention-projection-closure.md)。模型事实及环境只引用 [MODEL](../docs/MODEL.md)、[BUILD §1](../docs/BUILD.md#1-支持环境)，契约与理由唯一归 ENGRAM/D0037。
- 范围外：tokenizer/token_map/哈希表生成、token→hash、压缩 id 缓存；layer.1 Block、layer.14/其他层/完整模型；embedding/head、多步 decode、缓存生命周期、多 token/batch/prefill、跨层共享/CED、Compressor/Indexer/相关 FP4、DSpark/多模态、预取/生产加载器/pack、SIMD/CUDA/多卡及优化。P0005、CI、bench 不变，不改只读镜像、冻结工件或旧已验收语义，不声明 minor 里程碑。
- 依 D0011：ENGRAM 只收新增规则，D0037 只记理由，MODEL §4/BUILD §7 登记覆盖/运行，状态只归 P/STATUS。范围外方向不自动成为欠账；实际移交须另立接收 P。用户本次接受既有唯一归档与知识处置，无需新增重复正文。

### 最终证据

- 已审参照，ENV-A：新增 30 项（26 + 定向 4）通过，旧方法 AST 一致；真实小链、受控完整形状及极端值注入区分，13 类接线变体与 clamp/消去归约/有限 qk 溢出检出。仅新组合隔离旧反量化的 DAZ 敏感载体并保留 sticky，真实次正规行回归通过。报告 `scratch/p0045-reference/reconciled.json`，SHA-256 `8d22031dd8e6a5b61261a65b63b4d1a98ca248bf91981dfffd662b6b20fb66ac`；驱动 error/skip/无匹配退出 1/1/2，旧 oracle 未改。合法最终 BF16 Inf 未证明成功全链可达。
- 已审生产工作树，ENV-A：四新增目标无告警，三配置 CTest 各 4/4、scalar 12/12（含两个驱动控制）、合成绑定 11/11；源码/执行器身份稳定。报告 `scratch/p0045-production/worktree-1792912479602396949/report.json`，SHA-256 `21b0be6c8430a5b5106cf35ed6194ee621a077191e69e99e5b8f849bf164f5f9`，dirty=true、非正式。初期编译/协议与无效 alias 夹具已在稳定窗口前修正，不称初轮全过。
- 独立干净增量，ENV-A：`86f093d` 经 `git clone --no-local --no-checkout` detached 到 `/tmp/p0045-clean-zj5a0fmx/repo`，三构建均源码外。Debug/Release/core ASan+UBSan 各 4/4，scalar 12/12、合成绑定 11/11；472 跟踪文件逐字节匹配提交，12 执行器起止稳定，13 命令/26 日志无告警、测试 skip 或 sanitizer 报告。报告 `scratch/p0045-clean/formal-1792913208764024499/report.json`，SHA-256 `aedb69988dc82e3802e7359a1d284acf5585aeef054a7b2c77f11810187461ad`。
- 两驱动各启动一次并按输入复用参照；合成绑定的 `--asan-exe` 会追加，故正常合成链为三种 exe、四次调用（ASan 冗余一次），不称每 exe 仅一次，也不把它当全套进程总数。ASan 仅指定 C++ 测试/子进程预载，Python/CTest/编译器不预载。PROT_NONE 拒绝普通/观测均验，地址末端溢出直接测普通；完整形状合成消费与小尺寸数值 parity 分开。
- 正式真实消费，ENV-A：同一干净提交绑定快照 `2cba9e42` 的 layers.1.engram 六张量，按显式配方读取 24 行（含末行、零行及重复）和同行 scale，实际完整 wkv/q/k 参与计算。一次新参照供 Debug/Release 普通/trace 复用，227424 比较通过（对参照 186464、普通/trace 互比 40960）。同目录 `formal-engram-1792913460045010588.json`，SHA-256 `b46f2bf59899ae352984ac099c351fd2ab93e02e36235b0f3ab786ff8c676038`；formal_clean、dirty=false、无期望缓存，101 源文件、14 模块、两执行器及六处内部边界身份稳定。只证明此人工输入的消费，不证明桶段、token→hash、真实激活或 layer.1 整层。
- 主只读核对全部日志/身份与正式字段通过；同目录 `reconciled.json`，SHA-256 `6c9420138ceba304b1045f4fa6d220aa25c64c8a4be3b15ecb65e25967fc8c03`。干净增量、知识路由及正式真实报告独立核验无阻塞；必要载荷、响应指纹及比较统计一致，未重算数值。正式样本未覆盖零符号或 Inf；用户本次最终接受正式证据与知识处置。

### 评审处置

- 2026-10-25：用户确认范围并授权起草，登记 draft；随后批准 P、要求按文档减负推进，转 active 并建立本项分支。
- 2026-10-25：用户批准 ENGRAM/D0037，D 转 accepted；继而批准参照及综合 30 项验证，进入生产。
- 2026-10-25：用户批准生产及工作树证据，要求继续；提交已审实现，完成独立干净增量和正式真实消费，按批准范围通过后阶段合入，最终知识及结项仍保留人工关口。
- 2026-10-25：用户最终批准正式证据及知识处置，结项并同步 STATUS；不重复测试、合并或递增版本。

### 提交

- `86f093d`：已审契约、参照、生产、绑定工具与验证，携带有效 Oracle；VERSION 保持 0.1.44。
- `3e7b59d`：归档正式证据与知识路由，保留人工收尾。
- `e2de991`：`--no-ff` 阶段合入 main，VERSION 由 0.1.44 递增至 0.1.45；受测实现不变，当时 status active、knowledge pending。
- 本次仅提交最终人工批准与结项簿记，不重复合并或递增 VERSION。

## 收尾

- 验收或停止依据：用户本次最终审议通过；继承已审契约、参照、生产及 `86f093d` 的独立干净三配置增量、正式真实消费和只读证据核验，全部约定交付与人工关口完成。阶段合入后实现未变，不重跑测试；覆盖限定如上，不宣称 token→hash、真实激活、layer.1 Block、完整模型、GPU 等价或性能。
- 知识处置：updated；唯一新增契约归 [ENGRAM](../docs/ENGRAM.md)，选择理由归 [D0037](decisions/d0037-engram-consumption.md)，覆盖归 [MODEL §4](../docs/MODEL.md#4-精确性链条)，运行入口归 [BUILD §7](../docs/BUILD.md#7-测试清单)。用户本次接受既有归档，无需新增重复正文。
- 剩余义务：无本项遗留或对外移交义务，followups 为空。token/hash 生成、其他层/完整模型及缓存等为独立未立项方向，不作为本项欠账；P0005 等范围外工作不变。
