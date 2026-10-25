---
id: P0046
title: 建立显式行材料与窗口快照上的 layer.1 单 token 完整层参照、生产 scalar 与真实权重闭环
status: active
created: 2026-10-25
updated: 2026-10-26
knowledge: pending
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
- [x] **联合预检、数值域与原子交付**：契约 §1～§3 的联合预检、跨组件存储分离、别名/尾部、外部拒绝零修改、运行/认证失败不交付及统一提交已验证。普通/观测资源与完整 MXCSR 的工作树证据、组件域区分和代表类限定已获用户本次批准；独立干净复现仍待完成。
- [ ] **layer.1 真实权重贯通**：交付契约 §4 的联合绑定工具与测试执行器，独立核对同一快照的实际字节和层身份，仅取所选 Engram 行。同一组人工有限残差、非默认 pre、position/history 与有序行材料贯穿整层，三个结果及全部约定接缝对照一次新参照，不拼接旧报告或沿用旧输出、旧专家选择；核对载荷、身份、读取边界和退出证据，缺材料、无匹配、skip 或故障不得记为通过。
- [ ] **增量复现与成本控制**：合成验证与静态审阅稳定、生产获审后，在已提交独立干净检出及源码外完成 ENV-A 的 Debug/Release/core ASan+UBSan 适用新增增量，无 skip、告警或非预期 sanitizer 报告，不扩大 scope。只运行新增组合、联合绑定、公共消费和实际受影响回归，不重跑旧全量或旧昂贵验收。正式真实组合集中一次，同一输入的新参照供普通/trace 和多执行器复用；核对 formal_clean、dirty=false 与身份稳定。有效性问题定向补证并记录影响，不设性能门槛。
- [ ] **治理、知识与人工收尾**：实现走本项短命分支，具备有效 Oracle 提交及仓库纪律、差异格式和引用检查，按既有流程合入，不声明 minor 里程碑。契约、参照、生产及最终正式证据/知识处置分别保留人工关口。依 D0011 完成唯一归档、MODEL §4 覆盖与 BUILD §7 运行登记，回填 knowledge/followups 并同步 STATUS；最终人工批准后方可结项，不以提交或阶段合入替代验收。

## 记录

### 范围与依据

- 前置为 [P0044](p0044-swa-block-closure.md)、[P0045](p0045-engram-consumption-closure.md)，均已结项且无遗留移交。新增契约唯一归 LAYER1_BLOCK，取舍归 D0038，既有组件规则只链接；模型事实与环境引用 MODEL、BUILD §1。
- 官方依据为只读镜像 `third_party/reference/inference/model.py:1261-1267` 的 Engram 前缀与 pre 传递及 `976-994` 的双半层接线。允许最小生产私有预检/范围枚举提取及工具层绑定辅助复用，不改旧公开语义、旧 oracle，不复制数值核心或扩成通用框架；实际受影响路径定向回归。
- 范围外：tokenizer/token_map、token→hash、桶段/行选择、压缩 id 缓存、整表加载/预取/缓存；多层链、其他层/完整模型、真实模型激活或连续缓存轨迹；Compressor/Indexer/CSA2/相关动态量化、跨层共享/CED、embedding/head、DSpark、多模态/token_mask；缓存所有权、多步 decode、多 token/batch/prefill、生产加载器/pack、SIMD/CUDA/多卡及优化。P0005、CI、bench 不变，不改只读镜像、冻结工件或手工修改 VERSION。
- 按 D0011，契约规则不在 P/D 重述，MODEL/BUILD 只登记实际覆盖及运行路由，状态只归 P/STATUS；临时草稿和证据进 scratch。契约及决策已获批准，新增能力按实际参照/生产交付分阶段登记。

### 最终证据

- 已审参照，ENV-A：稳定窗口新增 29/29，无 skip；独立期望不调用被测包装或 Block 核心造真值，旧 oracle 未改。注册核对正常 Debug/Release 同一 Python 入口，不扩 sanitizer scope；error/skip/无匹配退出 1/1/2。综合 `scratch/p0046-reference/reconciled.json`，SHA-256 `aa5b7950099b53d2c5261aed9cfe471685b2d629f99a1fd48ab8d3a82bc9aec1`。小尺寸真实链、受控完整形状与注入分开，快照变异非逐载荷动态穷举，用户已接受限定。
- 生产工作树，ENV-A：源码外 Debug/Release/core ASan+UBSan 四新目标重建、各 consumer/contract/certification 通过；一次多执行器 scalar 12/12、联合绑定合成 31/31，无 skip、告警或非预期 sanitizer 报告。主报告 `scratch/p0046-production/delta-1792944686499631913/report.json`，SHA-256 `c0c2b79c7ef554d02d49cf96ddc668723eb56fee3d235dc063393e64c03704bb`；490 源文件与 12 执行器起止身份稳定。综合 `scratch/p0046-production/reconciled.json`，SHA-256 `370382ed9657be117d48ad67ea244ea39f3684f421116fb53052d7f2b27690df`，dirty=true、formal_clean=false；最终三配置编译选项另经 `final-flags-1792946587201457683/report.json`（同生产证据目录）通过。
- 独立审阅发现的描述符快照、防读/认证负控、分片路径、区间映射、协议及 live 身份问题已修并复核无阻塞；旧 oracle/工具和生产算术未改。开发期 bypass 观测及短输入夹具失败已定向修复，不称首轮全过。两驱动均将 ASan 作为追加执行器，预载仅指定 C++ 子进程。
- 先前新入口三配置 32 模式环境/编译选项 CTest 各 4/4；仅继承未变数值核心及原断言，不称新增描述符快照/窄认证消息重跑全环境矩阵。早期窗口因工具暂误覆盖/恢复有两个测试文件漂移，不称全仓稳定；工具数值由最终稳定窗口取代。误纳入未修改 SWA 子层长 ASan 环境回归后已停止，不计通过，完整经过见综合报告。
- 覆盖限定只归 [MODEL §4](../docs/MODEL.md#4-精确性链条)，运行归 [BUILD §7](../docs/BUILD.md#7-测试清单)。用户本次批准生产及工作树证据，授权继续独立干净增量和正式真实权重；最终证据与知识处置仍保留人工审议。

### 评审处置

- 2026-10-25：用户同意 layer.1 完整层组合范围并授权起草，登记 draft。
- 2026-10-25：用户审议通过 P 并要求依文档减负原则推进；转 active，建立本项分支，形成 LAYER1_BLOCK 与 D0038 审议稿。
- 2026-10-25：用户审议通过 LAYER1_BLOCK 与 D0038 并要求开始实现；D0038 转 accepted，进入独立参照阶段。
- 2026-10-25：用户审议通过参照、29 项新增验证及其覆盖限定并要求继续；进入生产 scalar、联合权重工具与工作树增量阶段。
- 2026-10-26：用户审议通过生产实现、工作树增量及覆盖限定并要求继续；提交已审实现，推进独立干净复现与正式真实权重，最终人工收尾保留。

### 提交

- 本次实现入库：已审契约、参照、生产、联合绑定工具与验证；工作分支 `p0046-layer1-block-closure`，携带有效 Oracle，VERSION 保持 0.1.45。具体 SHA 由后续正式证据回填。

## 收尾

- 验收或停止依据：待执行与最终人工审议。
- 知识处置：pending；契约、D0038 及参照证据已获批准，参照覆盖/运行入口已回填，待生产与正式证据及其知识审议，不以阶段归档替代结项。
- 剩余义务：待验收时核定；当前无已移交义务，followups 为空，范围外方向不自动成为本项欠账。
