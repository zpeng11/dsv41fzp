---
id: P0065
title: 建立单序列 ratio-1 Full 完整 Block、整块统一提交与 layer.20 真实权重闭环
status: active
created: 2026-11-05
updated: 2026-11-06
knowledge: pending
docs: [docs/RATIO1_BLOCK.md, docs/RATIO1_ATTENTION_SUBLAYER.md, docs/FFN.md, docs/SWA_BLOCK.md, docs/MHC.md, docs/RATIO1_ATTENTION_RUNTIME.md, docs/MODEL.md, docs/BUILD.md]
bench: []
decisions: [D0011, D0029, D0036, D0039, D0053, D0056, D0057]
followups: []
---

## 意图

接续已结项的 P0064，将 ratio-1 Full Attention 残差子层与既有 FFN/MoE 残差子层组成首个 ratio-1 完整 Block。同一 P 交付独立 Python 组合参照、C++ scalar 与 layer.20 真实权重连续步进，证明两半层的残差/pre 接线及整块成功后状态与结果交付；不扩成跨层连续前向或完整模型。

## 验收

- [x] **范围与草案审议**：用户同意范围并要求起草，随后审议通过草案；转 active，按 D0011 进入精简组合契约/决策阶段，后续关口保留。
- [x] **契约与决策审议**：[RATIO1_BLOCK](../docs/RATIO1_BLOCK.md) 与 [D0057](decisions/d0057-ratio1-block-composition.md) 已获用户审议通过，D 转 accepted，从结项 main 建立本项分支进入独立参照；后续人工关口保留。接口、域与存储只归契约，取舍只归 D，旧公共语义不变。
- [x] **独立组合参照**：契约 §3 的普通/trace 共核心参照、独立组件期望与22方法单窗证据及披露限制已获用户审议，进入生产 scalar；旧 oracle 未改，小尺寸真实链与完整形状受控探针边界只归 MODEL §4。
- [x] **接缝与错误检出**：契约 §2～§3 的同次交接、错误接线求值及三类实际Block TU变体已获用户审议；差异字段及受控材料限制只归 MODEL §4。
- [x] **生产与联合边界**：契约 §4 的完整模型公共入口、联合预检/存储/资源/环境与三配置新增有效证据、必要直接回归已获用户审议，进入联合真实绑定。
- [x] **整块失败与重试**：后段FFN真实数值失败与耗尽保护、原状态重试及受控hc_post Inf→FFN拒绝组件边界已获审议；后者不冒称完整Block自然可达，具体覆盖与限制只归 MODEL §4。
- [ ] **layer.20 联合真实绑定**：交付契约 §5 的同快照 Attention/FFN 联合绑定与测试执行器，独立核对两组 hc/norm、Gate/bias、完整 routed 专家表及 shared 矩阵的实际层身份、dtype/shape 与载荷字节；保留未选 bias_vl 验证，采用文本路径，不扩成生产加载器。
- [ ] **真实完整 Block 闭环**：按契约 §5，以记录的人工有限残差/显式非默认 pre 从规范空状态至少连续五步实际调用新 Block。一次新组合参照比较完整有效 state、全部正式结果与两个新增接缝；FFN 路由来自同次 Attention 输出。工具不代做状态更新、不回灌前步残差作下一 token 输入，不拼旧报告/旧专家选择；缺材料、短读、绑定/协议/执行器/身份故障非零退出、不 skip。
- [ ] **增量与正式证据**：继承未受影响已审组件证据，只运行新增与实际受影响直接回归，不复跑旧全量、旧长验证或已封存证明。合成与静态审阅稳定后集中真实组合，一次新参照供普通/trace 与多执行器共享。ENV-A 源码外独立干净检出完成 Debug/Release/core ASan+UBSan 新增增量及完整形状五步真实六模式对照，无 skip、告警或非预期 sanitizer，formal_clean=true、dirty=false、运行窗口身份稳定；严格 sanitizer 只作用于指定子进程，原失败/继承限制如实保留，不设性能门槛。
- [ ] **知识与人工收尾**：契约/决策、参照、生产、真实权重及最终证据/知识充分性保留人工关口，测试通过不代替批准。实现从结项 main 建本项短命分支，计算/量化提交具有效 Oracle；合入前严格仓库检查、差异格式与修改页引用通过。最终获准后 --no-ff 合入，VERSION 仅随合并流程递增 patch，同提交同步 P/STATUS 与 knowledge/followups。

## 记录

### 范围与依据

- 前置 [P0064](p0064-ratio1-attention-sublayer-closure.md) 已在 `b83cf6e` 合入/结项，followups 为空；本项是新批准方向。计算复用 [P0037](p0037-ffn-sublayer-closure.md) 与 [P0061](p0061-ratio1-attention-runtime-closure.md)，[P0044](p0044-swa-block-closure.md)/D0036 供组合先例，旧证据继承。
- 唯一新增规则归 [RATIO1_BLOCK](../docs/RATIO1_BLOCK.md)，取舍归已审 D0057；官方接线、模型事实、ENV-A 及既有契约经该页路由。从 `b83cf6e` 的 main 建立 `p0065-ratio1-block-closure` 进入独立参照；沿 D0039，layer.20 只作真实绑定，不形成逐层专用包装路线。
- 按 D0011，本 P 验收改为引用差异契约章节，不重复接口/数值域/存储正文；新契约仅写组合差异，不抄旧子层算术、完整权重清单或内部 trace。实际交付后才向 MODEL §4/BUILD §7 登记覆盖/入口；knowledge 保持 pending，状态只归 P/STATUS。
- 范围外：Reindex/Reuse 残差子层或 Block、ratio-2 压缩 Block、Engram、CED 全局 KV、跨层连续 hidden/多层或三模式调度、完整模型、token 驱动 decode loop、共享所有权/通用事务框架、持久化/换出/截断/回滚重放、prefill/batch/多序列/任意 ratio 或 shape、生产加载器/新 pack、SIMD/CUDA/多卡与性能优化。不引入优化快路径或性能开关、不作 bench 论断。
- P0005 环境阻塞保持原项；不改只读镜像、冻结工件或旧 oracle，候选阶段不改 VERSION，无 minor 里程碑。范围外不自动成为本项义务或后续承诺；真实权重人工输入不证明实际模型激活、跨 token 连续 hidden、GPU parity 或性能。

### 最终证据

- **独立参照（已审）**，ENV-A：22方法单稳定窗22/22，无error/fail/skip；raw、命令、0600环境及870源码起止副本归 `scratch/p0065-reference/reference-weo7a9jk/`，摘要SHA-256 `1fbfccee3e3e791344a3a8c9e97d3c3565c6bd6b91d25e752440908c482ac965`。静态修测试默认值、嵌套、展开与列表材料后首次运行，旧49参照与main字节同。实际覆盖/限制只归MODEL §4，入口只归BUILD §7。
- 同根 `registration-tj0owjzq/` 只配置/列举、正常配置各一入口/sanitizer零；`cli-1vg9q3bh/` 三类拒绝均rc2，三窗870源码稳定。索引 `reference-effective-delivery.json`（SHA-256 `d2fe954bc0df3620a0a40d40037a75a65e25af0f62f8a96b30569b8de0b5adfa`）；独立审计 `independent-reference-audit.json`（SHA-256 `152dd2774bf9b5b0a8c9457413cdf5be8632fbe0b20f3beec40a82b82f60a63e`）核raw/权限、706非知识文件/49旧ref及后置登记无阻塞，`final-evidence-seal.json`封存。开发dirty=true/formal_clean=false，用户已审议参照/证据/限制，进入生产，不重跑已过参照。

- **生产 scalar（已审）**，ENV-A：公共入口、必要子层私有提取、三配置原生十二结果有效覆盖、十七方法共享上级对照、三类实际Block TU变体及六项旧子层直接回归到位；覆盖/限制只归 MODEL §4，入口只归 BUILD §7。有效窗归 `scratch/p0065-production/{build-3hxc83df,build-gf6bpvfo,build-oa3pujiy,native-891wjrel,direct-v9mq3g9n,parity-5vpvgl2s,sensitivity-__ofsam4,cli-64ukh87v}/`，880源码起止稳定、执行窗195产物稳定，无最终skip/告警/非预期sanitizer；有效索引 `production-evidence-index.json`（SHA-256 `944b84237129033399fed58f29e28574a99e15810936a19533169e38919ecaf2`）。
- 原Debug构建span模板错误、容量负例越界与共享方法/取证失败保留。原生仅续失败及未到达段，Debug consumer/success继承首窗，补窗只未调用Python CLI变化、164份C++依赖与195产物稳定，非全树稳定；原生有效汇总 `native-effective-delivery.json`（SHA-256 `aefe724123b0efe5eb74dfa5e339f12999eb5da7c63b7db65783a8e70a93ce0f`）。共享首窗17方法12过/五方法7失败，仅修记账、类别、材料与harness/原始流恢复后补11/11，六已过数值按AST/生产及ref身份继承，原39/补31调用工件保留；汇总 `scalar-effective-delivery.json`（SHA-256 `aa58cd8a70419bfa0ce9e27b4e4be6606a544f007d1188f880ab04d25d0e9ecb`），不称最终源码全套单窗。前后只分别重建contract与exec各六产物，生产库/已审参照不变。独立审计 `independent-production-audit.json`（SHA-256 `1d1effa6b745a6ec84432e54ec8ad92f6579797954b30cd9e7c0a1341db65c2a`）核raw/身份/继承/严格环境及后置知识无阻塞，同根 `final-evidence-seal.json`封存；本阶段dirty=true、formal_clean=false，未读真实权重；用户本次已审议生产、有效证据及限制，进入联合真实绑定，不替代后续干净正式证据。
- **layer.20 联合真实（开发 worktree，已核）**，ENV-A：完整形状五步、3 执行器×普通/trace=6 模式、2341 张量、384 专家、7 子进程、1,015,380 项比较，无失败；转换/执行 rc0、stderr 空，证据窗 start=end、885 源码/201 产物/脚本/预载稳定。dirty=true、formal_clean=false，不称正式。原报告 `scratch/p0065-checkpoint/real-r9pu1i84/real-report.json`（SHA-256 `70b66512c173aab4787edb5798fd932569fc8e75df0910861537750b95950bc0`），外层 `report.json`（SHA-256 `c9464cea1d03d2a9965ba093cad47a8aa51293440b99657d13e0069e54e83bad`），摘要 `scratch/p0065-final-prep/dev-real-summary.json`（SHA-256 `49639ccfd7787f1a970ffdcde2beb423a98f7543a8845b679dfeb285ac56b5b6`）；覆盖/限制只归 MODEL §4，入口只归 BUILD §7。用户明确授权据开发结果准备候选、提交及源码外干净正式验证；正式未完成，保持 active/knowledge pending。

### 评审处置

- 2026-11-05：用户同意完整 Block 范围并要求起草，登记 draft；随后审议通过草案，要求按既定文档减负原则继续，转 active 并形成差异契约/D0057。用户审议同意契约与决策、要求继续实现，D 转 accepted，从结项 main 建本项分支进入独立参照；随后审议同意参照、22方法证据与限制，进入生产；本次再审议通过生产实现、三配置增量有效证据、独立审计及披露限制，要求继续实现，进入 layer.20 联合真实权重集成；真实权重及最终人工关口保留。
- 2026-11-06：用户明确授权“审议同意，继续推进合入并结束生命周期”，据此完成开发 layer.20 联合真实五步六模式核验并准备候选提交与源码外干净正式验证；正式证据、独立审计及最终合入前仍不提前 completed/merge/VERSION。

### 提交

- 候选提交包含上述实现、契约/D0057、MODEL/BUILD 入口及本证据记录；VERSION 保持 0.1.64；提交 SHA 与源码外正式结果在后续证据登记/合入前回填，不 push/tag。

## 收尾

- 验收或停止依据：active；开发 layer.20 联合真实五步六模式已核（dirty/worktree），源码外干净正式验证、独立审计及最终合入待完成；未提前 completed。
- 知识处置：pending；新增契约、理由及实际覆盖/操作入口按上述路由归档，充分性留最终人工审议。
- 剩余义务：待实施及验收；followups=[]，无从前置 P 转入的剩余义务，范围外工作不作为本项欠账。
