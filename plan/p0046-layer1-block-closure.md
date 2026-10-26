---
id: P0046
title: 建立显式行材料与窗口快照上的 layer.1 单 token 完整层参照、生产 scalar 与真实权重闭环
status: completed
created: 2026-10-25
updated: 2026-10-26
knowledge: updated
docs: [docs/LAYER1_BLOCK.md, docs/ENGRAM.md, docs/SWA_BLOCK.md, docs/SWA_SUBLAYER.md, docs/FFN.md, docs/MHC.md, docs/MODEL.md, docs/BUILD.md]
bench: []
decisions: [D0011, D0036, D0037, D0038]
followups: []
---

## 意图

接续 P0044 的 layer.0 完整纯 SWA Block 与 P0045 的 layer.1 Engram 消费，在调用方显式提供有序行材料、残差、incoming pre 和同层窗口快照的前提下，建立 layer.1 的单 token 完整层闭环。交付实际贯通的独立参照、同契约生产 scalar 及 layer.1 真实权重证据，不以组件分别通过代替组合成立，也不扩成 token 选择、有状态或多层推理。

## 验收

- [x] **前置与组合契约审议**：继承 P0044、P0045 及上游已通过证据，不重跑前置验收。[LAYER1_BLOCK](../docs/LAYER1_BLOCK.md) 与 [D0038](decisions/d0038-layer1-block-composition.md) 已获用户本次人工批准，进入独立参照；固定层范围、接线、结果与失败域见契约 §1，不扩大旧 layer.0 公开契约或验收范围。
- [x] **独立组合参照与错误检出**：交付契约 §2 的普通/trace 共核心参照及独立期望，实际复用已验收组件。Engram 残差、pre 接线及完成求值后的错误检出经新增 29 项验证；小尺寸真实链、完整形状受控接线与边界注入的限定见下。用户本次批准参照及证据，进入生产编码。
- [x] **生产入口与同核心观测**：契约 §3 的 C++ scalar、构建、公共消费者及同核心观测已交付，三个正式结果与接缝直接对照本项参照；工作树验证及限定见下。用户本次批准生产及证据，进入提交后的正式干净验证。
- [x] **联合预检、数值域与原子交付**：契约 §1～§3 的联合预检、跨组件存储分离、别名/尾部、外部拒绝零修改、运行/认证失败不交付及统一提交已验证。普通/观测资源与完整 MXCSR 的工作树证据、组件域区分和代表类限定已获用户本次批准；已提交独立干净复现通过，正式报告见下。
- [x] **layer.1 真实权重贯通**：契约 §4 的同层联合字节绑定、所选行消费及完整真实组合已完成；同一人工输入贯穿整层，三个结果及接缝对照一次新参照，正式证据见下。用户本次最终审议接受正式证据及其覆盖限定。
- [x] **增量复现与成本控制**：生产获审后已在独立干净检出、源码外完成 ENV-A 三配置新增增量和集中一次正式真实组合；无 skip、告警或非预期 sanitizer 报告，不扩大 scope、无性能门槛。工作树误纳旧长回归和脚本筛选错误如实记录，不称全程无冗余；本轮只运行新增范围，身份及正式字段核对见下。
- [x] **治理、知识与人工收尾**：实现经本项分支、有效 Oracle 提交及 `--no-ff` 阶段合入，仓库纪律、差异格式和引用检查通过，不声明 minor 里程碑。契约、参照、生产已分别获批，用户本次最终接受正式证据与知识处置。依 D0011 接受既有唯一归档、MODEL §4 覆盖与 BUILD §7 运行登记，回填 knowledge updated、followups 并同步 STATUS，据此结项。

## 记录

### 范围与依据

- 前置为 [P0044](p0044-swa-block-closure.md)、[P0045](p0045-engram-consumption-closure.md)，均已结项且无遗留移交。新增契约唯一归 LAYER1_BLOCK，取舍归 D0038，既有组件规则只链接；模型事实与环境引用 MODEL、BUILD §1。
- 官方依据为只读镜像 `third_party/reference/inference/model.py:1261-1267` 的 Engram 前缀与 pre 传递及 `976-994` 的双半层接线。允许最小生产私有预检/范围枚举提取及工具层绑定辅助复用，不改旧公开语义、旧 oracle，不复制数值核心或扩成通用框架；实际受影响路径定向回归。
- 范围外：tokenizer/token_map、token→hash、桶段/行选择、压缩 id 缓存、整表加载/预取/缓存；多层链、其他层/完整模型、真实模型激活或连续缓存轨迹；Compressor/Indexer/CSA2/相关动态量化、跨层共享/CED、embedding/head、DSpark、多模态/token_mask；缓存所有权、多步 decode、多 token/batch/prefill、生产加载器/pack、SIMD/CUDA/多卡及优化。P0005、CI、bench 不变，不改只读镜像、冻结工件或手工修改 VERSION。
- 按 D0011，契约规则不在 P/D 重述，MODEL/BUILD 只登记实际覆盖及运行路由，状态只归 P/STATUS；临时草稿和证据进 scratch。契约及决策已获批准，新增能力按实际参照/生产交付分阶段登记。

### 最终证据

- 已审参照，ENV-A：稳定窗口新增 29/29，无 skip；独立期望不调用被测包装或 Block 核心造真值，旧 oracle 未改。注册核对正常 Debug/Release 同一 Python 入口，不扩 sanitizer scope；error/skip/无匹配退出 1/1/2。综合 `scratch/p0046-reference/reconciled.json`，SHA-256 `aa5b7950099b53d2c5261aed9cfe471685b2d629f99a1fd48ab8d3a82bc9aec1`。小尺寸真实链、受控完整形状与注入分开，快照变异非逐载荷动态穷举，用户已接受限定。
- 已审生产工作树，ENV-A：三配置四目标及 consumer/contract/certification 通过，scalar 12/12、联合合成 31/31，490 源文件/12 执行器稳定，无 skip、告警或非预期报告。综合 `scratch/p0046-production/reconciled.json`，SHA-256 `370382ed9657be117d48ad67ea244ea39f3684f421116fb53052d7f2b27690df`，含稳定 delta、编译选项与原始日志指针；dirty=true、非正式。
- 审阅发现的快照/负控、分片/区间、协议/live 身份问题及开发期夹具失败已修并复核，旧 oracle/工具和算术未改，不称首轮全过。早期两文件漂移及误纳旧 SWA 长 ASan 回归中断均保留，不计通过；旧环境仅 scoped 继承，最终干净窗口已重跑全部新增环境。两驱动 ASan 追加/仅子进程预载的运行规则归 BUILD。
- 独立干净增量，ENV-A：`32d5cea` 经 `git clone --no-local --no-checkout` detached 到 `/tmp/p0046-clean-3l508fur/repo`，三构建均源码外；Debug/Release/core ASan+UBSan 各 5/5，scalar 12/12、联合绑定合成 31/31，无 skip、告警或非预期 sanitizer 报告。490 跟踪文件逐字节匹配提交、12 执行器起止稳定；16 命令/32 日志核验通过。报告 `scratch/p0046-clean/formal-1792950766105847656/report.json`，SHA-256 `90fa62f89996d78dab03a24a0443271c995638e3b8b5c6d27f434bf8ffdff390`。首个脚本筛选重复编译选项入口，在测试执行前断言失败；精确筛选后完整重跑通过，不改受测实现。
- 正式真实组合，ENV-A：同一干净提交绑定快照 `2cba9e42` 的 layers.1 全部文本路径 2339 张量（Engram 6、Attention 17、FFN 2316，含完整 384 专家表），未选视觉 bias 不绑定；选定 24 行含重复/末行/行号 0，同行 scale 有界读取。wo_a 全量转换 33554432 个 BF16 对照通过；人工残差/非默认 pre/历史在 p=65 贯穿整层，一次新参照供 Debug/Release 普通/trace 复用，207904 项比较一致（165912 对参照、41992 普通/trace 互比）。同目录 `formal-layer1-block-1792956294163334542.json`，SHA-256 `89cd9f63948a95797c88fb75b9bcf4f05f953ef5c9fb27ce2eef345d5b6b198a`；formal_clean、dirty=false，127 源文件/30 模块及两执行器身份稳定。
- 干净与正式证据综合 `scratch/p0046-clean/formal-1792950766105847656/reconciled.json`，SHA-256 `7de026238407ba553077d6e8d50af837e5c4288f1c86ab3959e084530cdbe95a`；独立只读审阅干净/正式证据无阻塞，核对封存响应指纹与计数，未重算数值。覆盖限定归 [MODEL §4](../docs/MODEL.md#4-精确性链条)，运行归 [BUILD §7](../docs/BUILD.md#7-测试清单)，最终证据与知识处置已获用户本次审议接受。

### 评审处置

- 2026-10-25：用户同意 layer.1 完整层组合范围并授权起草，登记 draft。
- 2026-10-25：用户审议通过 P 并要求依文档减负原则推进；转 active，建立本项分支，形成 LAYER1_BLOCK 与 D0038 审议稿。
- 2026-10-25：用户审议通过 LAYER1_BLOCK 与 D0038 并要求开始实现；D0038 转 accepted，进入独立参照阶段。
- 2026-10-25：用户审议通过参照、29 项新增验证及其覆盖限定并要求继续；进入生产 scalar、联合权重工具与工作树增量阶段。
- 2026-10-26：用户审议通过生产实现、工作树增量及覆盖限定并要求继续；提交已审实现，推进独立干净复现与正式真实权重，最终人工收尾保留。
- 2026-10-26：用户最终审议通过正式证据、覆盖限定及知识处置并要求继续；结项并同步 STATUS，不重复测试、合并或递增 VERSION。

### 提交

- `32d5cea`：已审契约、参照、生产、联合绑定工具与验证，携带有效 Oracle；VERSION 保持 0.1.45。
- `3f056b8`：归档正式证据与知识路由，保留最终人工关口。
- `8b10114`：`--no-ff` 阶段合入 main，VERSION 由 0.1.45 递增至 0.1.46；受测实现不变，当时 status active、knowledge pending。
- 本次仅提交最终人工批准与结项簿记，不重复合并或递增 VERSION。

## 收尾

- 验收或停止依据：用户本次最终审议通过；继承已审契约、参照、生产与 `32d5cea` 的独立干净三配置增量、正式真实组合及只读核验，全部约定交付和人工关口完成。阶段合入后实现未变，不重跑测试；覆盖限定见 MODEL §4，不宣称 token 驱动推理、真实激活/缓存轨迹、多层/完整模型或性能成立。
- 知识处置：updated；唯一组合契约归 [LAYER1_BLOCK](../docs/LAYER1_BLOCK.md)，选择理由归 [D0038](decisions/d0038-layer1-block-composition.md)，实际覆盖归 [MODEL §4](../docs/MODEL.md#4-精确性链条)，运行入口归 [BUILD §7](../docs/BUILD.md#7-测试清单)。用户本次接受既有归档及知识处置，无需新增重复正文。
- 剩余义务：无本项遗留或对外移交义务，followups 为空。token/hash 与行选择、多层、压缩索引及缓存等为独立未立项方向，不作为本项欠账；P0005 等范围外工作不变。
