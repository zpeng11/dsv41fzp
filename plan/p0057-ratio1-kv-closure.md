---
id: P0057
title: 建立 ratio-1 同源主 KV／索引 K 双路行生产、生产 scalar 与 layer.20 真实权重闭环
status: completed
created: 2026-10-30
updated: 2026-10-31
knowledge: updated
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
- [x] **新增接缝与错误检出**：覆盖首位置、非零奇偶位置、上下文末位置/越界、零符号与阶段舍入；检出位置/槽号混用、先旋转再索引投影、两路量化配置串线及绕过 BF16 落点等适用错误。实际源码变体须在同例正确基线下完成错误求值，并改变数值、接缝或正式产物；拒绝、崩溃和执行器故障不算数值检出，不重证旧组件内部边界。
- [x] **生产 scalar 与整体交付**：契约 §4 的生产 scalar、公共消费及同核心观测已交付；用户审议通过三配置新增 C++ 验证、26方法共享上级对照、三类实际源码变体及独立核验/覆盖限制，进入真实权重阶段。联合预检、整体交付、资源与完整 MXCSR 代表验证的具体覆盖只归 MODEL §4，不推定正式干净或真实绑定成立。
- [x] **layer.20 真实权重闭环**：用户审议通过同快照四张量有界绑定、25方法新增合成、完整形状五步三配置六模式工作树对照及独立核验/覆盖限制。位置、编码、接缝与既有 BF16 重建均有实际证据；具体覆盖只归 MODEL §4，不推定真实模型激活、完整层或独立干净正式验收。
- [x] **增量与正式证据**：继承已审旧证据，仅执行新增验证及实际修改影响的直接回归，不重跑旧全量、旧长验证或同阶段已封存证明。合成及静态审阅稳定后集中真实组合，同次新参照供普通/trace 与多执行器复用；源码外独立干净检出完成 ENV-A Debug/Release/core ASan+UBSan 新增增量及正式真实对照，无 skip、告警或非预期 sanitizer 报告，formal_clean、dirty=false、运行窗口身份稳定，不作性能论断。
- [x] **治理、知识与人工收尾**：草案、契约/决策、参照、生产、真实权重及最终证据/知识充分性保留人工关口。实现走本项短命分支，计算/量化提交携带有效 Oracle；合入前严格仓库检查及修改页引用核对通过。按 D0011 单源归档，最终获准后 --no-ff 合入，VERSION 仅随合并递增 patch，同提交同步 P/STATUS、knowledge 与 followups；不以测试通过或合入替代人工验收。

## 记录

### 范围与依据

- 前置 [P0048](p0048-fp4-kv-index-quant-closure.md)、[P0050](p0050-compressed-kv-closure.md)、[P0055](p0055-candidate-indexer-closure.md)、[P0056](p0056-reindex-indexer-closure.md) 已结项，无移交；沿 [D0039](decisions/d0039-two-layer-forward-composition.md) 非逐层包装。模型事实只归 [MODEL](../docs/MODEL.md)，环境限 [BUILD §1](../docs/BUILD.md#1-支持环境) ENV-A。
- 官方依据及新增接线、位置、接口/观测、失败和真实绑定唯一归 [RATIO1_KV](../docs/RATIO1_KV.md)，取舍归 [D0049](decisions/d0049-ratio1-kv-composition.md)；契约与决策已获审，不在本 P 重复规则正文。
- 交付限独立双路入口、Python 参照、df_attn scalar/公共头、最小私有观测、增量验证及 layer.20 测试侧绑定。旧 `ratio1_index_k`、ratio-2 与量化/pack 语义不变，不泛化 ratio/shape。
- 范围外：Full/Reindex/Reuse 主注意力及选择交接、状态/历史/cache/session runtime、上游残差及 FFN/MoE/Block/跨层前向、CED、通用批量/多序列、生产加载器、新 pack、SIMD/CUDA/多卡与性能。P0005、只读镜像与冻结工件不变，不声明 minor 里程碑。
- 按 [D0011](decisions/d0011-doc-single-source.md)，新知识集中单页，旧组件正文留原位，MODEL §4 与 BUILD §7 登记实际覆盖/入口；本 P 只留范围、验收与证据指针。

### 最终证据

以下均限 ENV-A；实际覆盖归 MODEL §4，运行入口归 BUILD §7。各阶段目录保存原始流、源码、失败披露及 `evidence-seal.json`，历史工作树证据非正式，不追认为最终源码单窗全过。

- **参照（已审）**：33方法跨两稳定窗、36次执行；首32项及审阅后四项定向补证通过，84份继承材料未变。`scratch/p0057-reference/reference-delivery.json` SHA-256 `28cac0e408858ba34d7b85f5c05ddeabbf23a419fc3edb3b9ecb61de3bf80406`；同目录独立核验 SHA-256 `9f4817595147134ccc69f29e7f442e6bec661c931b113fac24f06fc9e1599aec`，36类零不匹配。
- **生产（已审）**：三配置12个原生入口、26方法共享对照及三类源码变体通过；合同辅助类型首编译失败及守卫补强保留，仅六入口定向补证，90份继承材料未变。`scratch/p0057-production/production-delivery.json` SHA-256 `9d950637cf89e0a0afb430a5a3dd8f41623882adbe04b5d1fa7962669640a3d5`；同目录独立核验 SHA-256 `7da9ee7677718afadde107e9a55ab7ce4f7cdd992726106b22f1f8a2260cb7a1`，14类零实质不匹配。
- **工作树真实阶段（已审）**：25方法有效证据跨三窗29次执行；两辅助error及一次诊断断言失败仅定向修复。完整形状五步三配置六模式51,000项一致，230份继承工件未变；初始清单误含新执行器的原表保留。`scratch/p0057-checkpoint/checkpoint-delivery.json` SHA-256 `cd421256f5a165700bee7e706dce8204a5d6a66214cf0fa72f39575e9a70ab06`；同目录独立核验 SHA-256 `78294431da480b46b5f1da5fb9ba9bba00fe4c02655e5db348fe8f293eed8630`，17类零实质不匹配；14,372工件封存。
- **独立干净正式阶段（已审）**：受测提交 `9024828` 在源码外独立检出，715份受跟踪源码起止一致。三配置仅构建四个新增目标及依赖，编译选项/注册和12个原生入口通过；共享 scalar26方法、合成25方法各单窗通过，无skip或非预期sanitizer报告。继承已审参照/源码变体，不重跑旧套件。一次新参照五次trace、零普通调用供六模式，51,000项一致，六进程rc0/stderr空，formal_clean=true、dirty=false、内外身份稳定。`scratch/p0057-formal/real/report.json` SHA-256 `b0d0798a8eaacb7f319ac8f002979e066aa7e81332da3d6483588ef42e3b2489`；同目录 `formal-delivery.json` SHA-256 `7e3da6c9a228b5f2b3988c5b1c4ff2c9bcf7cbad629eafe9cfcf2cbb35451838`，绑定28命令、源码及构建工件。装配摘要三字段误读仅按未变报告补齐，原稿保留，未重算数值；知识/治理审阅无阻塞。独立非数值核验 `independent-audit.json` SHA-256 `61074ff389b33592483b8f99189d356466be10affdc89f5f90a1c12cc9605867`，29组零实质不匹配；同目录 `evidence-seal.json` 封存1,895工件，全部哈希核对通过。

### 评审处置

- 2026-10-30：用户同意范围，要求起草 P；随后审议同意草案，沿 D0011 减负推进，转 active。
- 2026-10-31：用户审议通过契约及 D0049，D 转 accepted；建立本项分支，进入独立参照。
- 2026-10-31：用户审议通过参照、33项新增验证、覆盖限制及独立核验，进入生产。
- 2026-10-31：用户审议通过生产、三配置增量、共享对照、源码变体及独立核验，进入四张量真实阶段。
- 2026-10-31：用户审议通过真实阶段及独立核验；另明确授权仅本地受测提交供独立干净验证。
- 2026-10-31：用户最终审议同意正式证据、覆盖限制、独立核验及知识处置并要求继续；完成本地归档及 --no-ff 合入，同提交结项与递增 patch。

### 提交

- `902482808b9f864b87d0127b14737d2c5b562ed0`：已审参照、生产及真实绑定受测提交，带 Oracle 尾注，正式证据保持 VERSION 0.1.56 身份。
- `bad0891ceaac897553bdd2fc075f32f99b19293e`：独立干净正式证据与单源归档，不改受测代码。
- 本次 `Merge P0057`：本地 --no-ff 合入，同步生命周期、知识处置及 VERSION 0.1.56→0.1.57。

## 收尾

- 验收或停止依据：用户最终人工审议通过全部约定交付、独立干净正式证据、接缝/错误检出与覆盖限制；七项验收成立，P completed。未验证部分以 MODEL §4 为准。
- 知识处置：updated；组合契约归 [RATIO1_KV](../docs/RATIO1_KV.md)，取舍归 [D0049](decisions/d0049-ratio1-kv-composition.md)，实际覆盖归 [MODEL §4](../docs/MODEL.md#4-精确性链条)，复现入口归 [BUILD §7](../docs/BUILD.md#7-测试清单)，知识充分性已获人工确认。
- 剩余义务：无本项范围内遗留或必要知识缺口，followups=[]；范围外能力不记作本项欠债，不预建接收 P。
