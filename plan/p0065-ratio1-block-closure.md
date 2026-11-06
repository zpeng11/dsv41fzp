---
id: P0065
title: 建立单序列 ratio-1 Full 完整 Block、整块统一提交与 layer.20 真实权重闭环
status: completed
created: 2026-11-05
updated: 2026-11-06
knowledge: updated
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
- [x] **layer.20 联合真实绑定**：交付契约 §5 的同快照 Attention/FFN 联合绑定与测试执行器，独立核对两组 hc/norm、Gate/bias、完整 routed 专家表及 shared 矩阵的实际层身份、dtype/shape 与载荷字节；保留未选 bias_vl 验证，采用文本路径，不扩成生产加载器。
- [x] **真实完整 Block 闭环**：按契约 §5，以记录的人工有限残差/显式非默认 pre 从规范空状态至少连续五步实际调用新 Block。一次新组合参照比较完整有效 state、全部正式结果与两个新增接缝；FFN 路由来自同次 Attention 输出。工具不代做状态更新、不回灌前步残差作下一 token 输入，不拼旧报告/旧专家选择；缺材料、短读、绑定/协议/执行器/身份故障非零退出、不 skip。
- [x] **增量与证据继承（按用户最新指示调整）**：不复跑已审组件、旧全量或已完成长验证。ENV-A 源码外干净f2aa303完成 Debug/Release/core ASan+UBSan 新增构建、12原生、六直接回归、17共享与16合成，无skip/告警/非预期sanitizer且起止身份稳定；完整形状五步真实六模式继承已完成并独立审计的开发原窗，核受测非知识blob一致。原约定另求formal_clean真实已尝试但未完成；用户明确要求不重复该长验证并继续合入结项，接受上述组合，不改标dirty/formal_clean、不将未完成窗计通过、不保留再次长跑义务。严格sanitizer仅指定子进程，原失败/继承限制保留，无性能门槛。
- [x] **知识与人工收尾**：契约/决策、参照、生产、真实权重及最终证据/知识充分性保留人工关口，测试通过不代替批准。实现从结项 main 建本项短命分支，计算/量化提交具有效 Oracle；合入前严格仓库检查、差异格式与修改页引用通过。最终获准后 --no-ff 合入，VERSION 仅随合并流程递增 patch，同提交同步 P/STATUS 与 knowledge/followups。

## 记录

### 范围与依据

- 前置 [P0064](p0064-ratio1-attention-sublayer-closure.md) 已在 `b83cf6e` 合入/结项，followups 为空；本项是新批准方向。计算复用 [P0037](p0037-ffn-sublayer-closure.md) 与 [P0061](p0061-ratio1-attention-runtime-closure.md)，[P0044](p0044-swa-block-closure.md)/D0036 供组合先例，旧证据继承。
- 唯一新增规则归 [RATIO1_BLOCK](../docs/RATIO1_BLOCK.md)，取舍归已审 D0057；官方接线、模型事实、ENV-A 及既有契约经该页路由。从 `b83cf6e` 的 main 建立 `p0065-ratio1-block-closure` 进入独立参照；沿 D0039，layer.20 只作真实绑定，不形成逐层专用包装路线。
- 按 D0011，本 P 验收改为引用差异契约章节，不重复接口/数值域/存储正文；新契约仅写组合差异，不抄旧子层算术、完整权重清单或内部 trace。实际覆盖/入口归 MODEL §4/BUILD §7，知识充分性经独立复核核定，状态只归 P/STATUS。
- 范围外：Reindex/Reuse 残差子层或 Block、ratio-2 压缩 Block、Engram、CED 全局 KV、跨层连续 hidden/多层或三模式调度、完整模型、token 驱动 decode loop、共享所有权/通用事务框架、持久化/换出/截断/回滚重放、prefill/batch/多序列/任意 ratio 或 shape、生产加载器/新 pack、SIMD/CUDA/多卡与性能优化。不引入优化快路径或性能开关、不作 bench 论断。
- P0005 环境阻塞保持原项；不改只读镜像、冻结工件或旧 oracle，候选阶段不改 VERSION，无 minor 里程碑。范围外不自动成为本项义务或后续承诺；真实权重人工输入不证明实际模型激活、跨 token 连续 hidden、GPU parity 或性能。

### 最终证据

- 覆盖/限制只归MODEL §4，入口归BUILD §7；以下为ENV-A过程与验收索引，不重复契约。各原报告、失败及跨窗继承历史保留，起止快照非持续监控。
- **已审参照/生产**：参照22/22单窗，`scratch/p0065-reference/reference-effective-delivery.json` SHA-256 `d2fe954bc0df3620a0a40d40037a75a65e25af0f62f8a96b30569b8de0b5adfa`；同根独立审计 `152dd2774bf9b5b0a8c9457413cdf5be8632fbe0b20f3beec40a82b82f60a63e`。生产原生12有效结果、17有效共享方法、三TU变体及六直接回归，`scratch/p0065-production/production-evidence-index.json` SHA-256 `944b84237129033399fed58f29e28574a99e15810936a19533169e38919ecaf2`，独立审计 `1d1effa6b745a6ec84432e54ec8ad92f6579797954b30cd9e7c0a1341db65c2a`；两根final-evidence-seal保留全部原始失败与继承索引，不重跑已过参照/变体。
- **联合合成开发**：`scratch/p0065-checkpoint/{synthetic-exc_37jc,synthetic-1szytsll}`，首16方法11过/五方法八失败，测试层最小修后只补六方法、继承十项，22次执行组成16有效覆盖；`synthetic-effective-delivery.json` SHA-256 `ce4ce2f9646fb91443327b4a26a6ad38b8e0e9333f1403d00fad025fb7406fc0`，独立审计 `6907a4b76886d506aeec5d959bcde19ac0cebc62a6126e549cb4cc652bd0edce`。源码/产物各窗稳定，不冒称历史最终源单窗全过。
- **唯一完成的真实长验证**：同根 `real-r9pu1i84/real-report.json` SHA-256 `70b66512c173aab4787edb5798fd932569fc8e75df0910861537750b95950bc0`，外report `c9464cea1d03d2a9965ba093cad47a8aa51293440b99657d13e0069e54e83bad`；五步/三配置六模式/1015380项、七进程rc0空stderr，885源码/201产物/脚本/预载稳定。独立审计 `independent-real-audit.json` SHA-256 `c49b871c85ee1b3258f763c732224b21aba0781cb2ae725e0c31f183a988938b`；dirty=true、formal_clean=false原标记不变。
- **干净增量**：受测f2aa303的外部detached检出，`scratch/p0065-final-20261106-012104/{build,native,direct,scalar,checkpoint}`各report通过；三配置六目标、12原生/六直接/17共享/16合成，885源码起止稳定、执行207产物稳定，无skip/告警/非预期sanitizer。受测663域文件/721非知识blob与开发真实相同，只有四页知识登记改变，按身份继承真实数值，不认证干净新二进制完整权重求值。
- **未完成尝试与验收调整**：同根real仅到conversion_done、零完成oracle步，无结束report/run-all，当前无进程，停止原因未知；保留现场、不计通过。用户随后明确不重复长验证并继续合入结项，故采用干净增量+原开发真实组合，不要求再长跑、不声称formal_clean真实成立；该处置不是将失败报告改写成功。

- **独立收尾核定**：`scratch/p0065-final-prep/closure-evidence-audit.json` SHA-256 `04f6e0b65ef09ffd0937fa6f504f0d81e65341a498c764b1ad26f2db8f6dccd2`；同根 `closure-knowledge-review.json` SHA-256 `688a99867e17bbd143a09471a54250fe696f9efad801382fb535129a6454c64a`。两者无阻塞，仅核已有证据/知识、不重算数值；充分性及用户最新验收处置已核，后续只机械互链/状态/版本回填。

### 评审处置

- 2026-11-05：用户同意完整 Block 范围并要求起草，登记 draft；随后审议通过草案，要求按既定文档减负原则继续，转 active 并形成差异契约/D0057。用户审议同意契约与决策、要求继续实现，D 转 accepted，从结项 main 建本项分支进入独立参照；随后审议同意参照、22方法证据与限制，进入生产；本次再审议通过生产实现、三配置增量有效证据、独立审计及披露限制，要求继续实现，进入 layer.20 联合真实权重集成；真实权重及最终人工关口保留。
- 2026-11-06：用户先授权推进合入结项，提交候选并完成上述干净增量；随后明确“我审议同意，帮我继续推进合入并完结生命周期，不要重复跑这个长验证”。按最新指示调整证据验收为干净增量+已审开发真实的身份继承组合，保留formal_clean真实未成立的边界，原长验证重复要求不再作为剩余义务；独立核证与知识充分性成立后按授权结项，不另索批准或重跑长验证。

### 提交

- 受测候选 `f2aa30313e1be73d83352ba156caa75a038e91e8`；证据登记 `13c914c` 仅四页知识/验收，不改受测实现。随后本地--no-ff合入，同一合并提交同步P/STATUS终态及VERSION 0.1.64→0.1.65；不push/tag。

## 收尾

- 验收或停止依据：completed；干净新增增量及唯一完成的开发五步真实证据、源码身份继承与独立收尾审计成立，按用户最新不重复长验证并合入结项的明确授权验收；未完成formal real不计通过，原非正式标记与限制保留。合入前严格仓库检查E=0/W=0、差异格式及引用通过，同一合并提交同步终态与版本。
- 知识处置：updated；长期组合契约归[docs/RATIO1_BLOCK.md](../docs/RATIO1_BLOCK.md)、取舍归[D0057](decisions/d0057-ratio1-block-composition.md)、实际覆盖与继承/未完成限制归[MODEL §4](../docs/MODEL.md#4-精确性链条)、入口归[BUILD §7](../docs/BUILD.md#7-测试清单)；独立知识复核无阻塞，未将必要知识deferred。
- 剩余义务：无，followups=[]；用户已取消重复长验证要求，未将其deferred或隐留为新P义务；范围外不作为本项欠账。
