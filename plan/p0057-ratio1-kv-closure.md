---
id: P0057
title: 建立 ratio-1 同源主 KV／索引 K 双路行生产、生产 scalar 与 layer.20 真实权重闭环
status: active
created: 2026-10-30
updated: 2026-10-31
knowledge: pending
docs: [docs/RATIO1_KV.md, docs/CANDIDATE_INDEXER.md, docs/COMPRESSED_KV.md, docs/FP4_ACTQUANT.md, docs/ROPE.md, docs/ATTENTION_PROJECTION.md, docs/MHC.md, docs/QUANT.md, docs/MODEL.md, docs/BUILD.md]
bench: []
decisions: [D0011, D0039, D0040, D0042, D0047, D0048, D0049]
followups: []
---

## 意图

接续已结项的 P0055、P0056，补齐 ratio-1 主 KV 行生产，使同次输入产生的未旋转 latent 正式派生主 KV 与索引 K 两路行，而非停留在索引侧或重复执行上游投影。在本项内完成组合契约、独立 Python 参照、生产 C++ scalar 与 layer.20 真实权重闭环；成功边界止于可供后续消费的正式行产物，不推定主注意力、缓存运行时或完整层成立。

## 验收

- [x] **契约与决策审议**：[RATIO1_KV §1～§5](../docs/RATIO1_KV.md) 及 [D0049](decisions/d0049-ratio1-kv-composition.md) 已获用户审议通过，进入独立参照与新增验证阶段；同源 latent、位置归属、正式输出、有限域、接口/最小观测与整体失败边界只归契约，保持旧公开语义及旧 oracle 不变。
- [x] **独立参照与期望**：契约 §3 的普通/trace 共核心参照、独立接缝/重建期望及33项新增验证已交付；用户审议通过参照、覆盖限制与独立核验，进入生产阶段。旧索引行逐字节兼容仅作补充，不代替主行独立期望；实际覆盖只归 MODEL §4，生产只对照验证链上一级。
- [ ] **新增接缝与错误检出**：覆盖首位置、非零奇偶位置、上下文末位置/越界、零符号与阶段舍入；检出位置/槽号混用、先旋转再索引投影、两路量化配置串线及绕过 BF16 落点等适用错误。实际源码变体须在同例正确基线下完成错误求值，并改变数值、接缝或正式产物；拒绝、崩溃和执行器故障不算数值检出，不重证旧组件内部边界。
- [x] **生产 scalar 与整体交付**：契约 §4 的生产 scalar、公共消费及同核心观测已交付；用户审议通过三配置新增 C++ 验证、26方法共享上级对照、三类实际源码变体及独立核验/覆盖限制，进入真实权重阶段。联合预检、整体交付、资源与完整 MXCSR 代表验证的具体覆盖只归 MODEL §4，不推定正式干净或真实绑定成立。
- [x] **layer.20 真实权重闭环**：用户审议通过同快照四张量有界绑定、25方法新增合成、完整形状五步三配置六模式工作树对照及独立核验/覆盖限制。位置、编码、接缝与既有 BF16 重建均有实际证据；具体覆盖只归 MODEL §4，不推定真实模型激活、完整层或独立干净正式验收。
- [ ] **增量与正式证据**：继承已审旧证据，仅执行新增验证及实际修改影响的直接回归，不重跑旧全量、旧长验证或同阶段已封存证明。合成及静态审阅稳定后集中真实组合，同次新参照供普通/trace 与多执行器复用；源码外独立干净检出完成 ENV-A Debug/Release/core ASan+UBSan 新增增量及正式真实对照，无 skip、告警或非预期 sanitizer 报告，formal_clean、dirty=false、运行窗口身份稳定，不作性能论断。
- [ ] **治理、知识与人工收尾**：草案、契约/决策、参照、生产、真实权重及最终证据/知识充分性保留人工关口。实现走本项短命分支，计算/量化提交携带有效 Oracle；合入前严格仓库检查及修改页引用核对通过。按 D0011 单源归档，最终获准后 --no-ff 合入，VERSION 仅随合并递增 patch，同提交同步 P/STATUS、knowledge 与 followups；不以测试通过或合入替代人工验收。

## 记录

### 范围与依据

- 前置 [P0048](p0048-fp4-kv-index-quant-closure.md)、[P0050](p0050-compressed-kv-closure.md)、[P0055](p0055-candidate-indexer-closure.md)、[P0056](p0056-reindex-indexer-closure.md) 已结项，无移交；沿 [D0039](decisions/d0039-two-layer-forward-composition.md) 非逐层包装。模型事实只归 [MODEL](../docs/MODEL.md)，环境限 [BUILD §1](../docs/BUILD.md#1-支持环境) ENV-A。
- 官方依据及新增接线、位置、接口/观测、失败和真实绑定唯一归 [RATIO1_KV](../docs/RATIO1_KV.md)，取舍归 [D0049](decisions/d0049-ratio1-kv-composition.md)；契约与决策已获审，不在本 P 重复规则正文。
- 拟交付独立双路入口、Python 编排参照、df_attn scalar/公共头、最小私有观测、增量验证及 layer.20 测试侧真实绑定工具/执行器。允许必要生产私有共核心提取，不重复 wkv/norm，不改旧 `ratio1_index_k`、ratio-2 入口或量化/pack 格式，不泛化任意 ratio/shape。
- 范围外：Full/Reindex/Reuse 主注意力及其选择发布/消费，Compressor pending 状态机、历史追加/缓存所有权/跨步事务/会话 runtime，mHC/attn_norm、FFN/MoE/完整 Block、跨层 hidden 连续前向，CED、通用 prefill/batch/多序列、生产加载器、新 pack、SIMD/CUDA/多卡与性能优化。P0005、只读镜像与冻结工件不变，不声明 minor 里程碑。
- 按 [D0011](decisions/d0011-doc-single-source.md)，新知识集中单页，旧组件正文留原位，MODEL §4 与 BUILD §7 仅在实际交付后登记覆盖/入口；本 P 只留范围、验收与证据指针，knowledge 保持 pending。

### 最终证据

- **参照（已审）**，ENV-A：33方法有效证据跨两稳定窗、36次执行；首窗32项通过，审阅后仅四项补强通过。Debug/Release 各注册一项，sanitizer scope 不注册；84份继承工件未变。原始窗/源码副本、方法映射及披露归 `scratch/p0057-reference/`，`reference-delivery.json` SHA-256 `28cac0e408858ba34d7b85f5c05ddeabbf23a419fc3edb3b9ecb61de3bf80406`；独立核验 `independent-audit.json` SHA-256 `9f4817595147134ccc69f29e7f442e6bec661c931b113fac24f06fc9e1599aec`，36类零不匹配，完整工件由 `evidence-seal.json` 绑定。修复仅测试辅助/守卫，未改参照或独立期望，不重跑旧套件。实际覆盖归 MODEL §4，运行归 BUILD §7，不在本 P 重述。

### 生产阶段交付（已审）

- ENV-A 三配置增量构建/选项及各七入口注册通过，新增 C++ 12入口、26方法共享上级对照及三类实际源码变体通过；审阅补强仅合同重建与六入口定向通过。首轮合同辅助类型编译失败、静态修正及守卫补强留存，不改数值核心/已审参照，不重跑旧套件，不称最终源码单窗全过。
- 26条命令原始窗/源码副本、变体编译/执行及三域审阅归 `scratch/p0057-production/`；`production-delivery.json` SHA-256 `9d950637cf89e0a0afb430a5a3dd8f41623882adbe04b5d1fa7962669640a3d5`；独立核验 `independent-audit.json` SHA-256 `7da9ee7677718afadde107e9a55ab7ce4f7cdd992726106b22f1f8a2260cb7a1`，14类零实质不匹配，完整工件由 `evidence-seal.json` 绑定。90份继承材料未变，工作树非正式；生产已获审，不外推真实绑定或独立干净验收。

### 真实权重阶段交付（已审）

- ENV-A 新增四张量工具/执行器及25方法合成；三配置构建/编译选项/各一入口注册通过。合成跨三稳定窗共29次执行：首25项23通过/2辅助error，修复后仅三项补证2通过/1诊断断言失败，再仅该方法通过；不改已审算术，不称最终源码单窗全过。
- 一次完整模型五步真实组合共享三配置普通/trace，51,000项比较一致，六进程rc0、stderr空，内外身份窗稳定；报告 `scratch/p0057-checkpoint/real-1793383613985844222/report.json` SHA-256 `dbeab1b5f1ddba5bc885f919c5918929fb9f406c9f62fac29e3d1c788de1e082`。原始窗/源码副本、三域审阅及披露归同阶段目录，`checkpoint-delivery.json` SHA-256 `cd421256f5a165700bee7e706dce8204a5d6a66214cf0fa72f39575e9a70ab06`。
- 独立非数值核验 `scratch/p0057-checkpoint/independent-audit.json` SHA-256 `78294431da480b46b5f1da5fb9ba9bba00fe4c02655e5db348fe8f293eed8630`，17类零实质不匹配；同目录 `evidence-seal.json` 绑定14,372工件。
- 230份继承工件未变；初始清单误含新执行器，原表保留且仅排除此项。工作树dirty=true、formal_clean=false；真实阶段已获审，独立干净及最终人工关口保留，knowledge pending，未提交/合入/推送/改版本。

### 评审处置

- 2026-10-30：用户同意同源双路行生产及 layer.20 真实权重闭环范围，并要求起草新 P；登记 draft。
- 2026-10-30：用户审议同意本 P 草案，并要求沿既定文档减负原则继续；转 active，起草单页 RATIO1_KV 契约及 D0049 提案，进入契约审议关口。
- 2026-10-31：用户审议通过契约及 D0049 并要求继续；D 转 accepted，建立 p0057-ratio1-kv-closure 分支，进入独立 Python 参照与新增验证。
- 2026-10-31：用户审议通过独立参照、33项新增验证、覆盖限制及独立核验并要求继续；登记参照验收，进入 C++ scalar、公共消费与新增生产验证。
- 2026-10-31：用户审议通过生产 scalar、三配置新增验证、共享上级对照、源码变体及独立核验/覆盖限制并要求继续；登记生产验收，进入 layer.20 四张量真实绑定与双路行组合验证，后续人工关口保留。
- 2026-10-31：用户审议通过真实阶段交付及独立核验并要求继续；登记真实阶段验收。随后明确授权仅在当前分支创建本地受测提交，供独立干净正式验证；不合入、不推送、不改 VERSION，最终人工关口保留。

### 提交

本地受测提交已获授权；固定本次已审源码供独立干净验证，提交身份由正式交付清单绑定。未授权合入、推送或改版本。

## 收尾

- 验收或停止依据：待阶段交付及最终人工验收后填写。
- 知识处置：pending；待新契约、取舍理由及实际覆盖/运行入口归档后回填。
- 剩余义务：待收尾核定；followups 暂为空，不为范围外候选预建接收 P。
