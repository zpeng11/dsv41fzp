---
id: P0043
title: 建立显式窗口快照上的单 token 纯 SWA Attention 子层参照、生产 scalar 与固定层真实权重闭环
status: active
created: 2026-10-23
updated: 2026-10-23
knowledge: pending
docs: [docs/SWA_SUBLAYER.md, docs/SWA_ATTENTION.md, docs/MHC.md, docs/FFN.md, docs/MODEL.md, docs/BUILD.md]
bench: []
decisions: [D0011, D0029, D0034, D0035]
followups: []
---

## 意图

接续已结项的纯 SWA 单步主体与 mHC/RMSNorm，将注意力侧补齐为可独立消费的单 token 残差子层，与 P0037 的 FFN 子层形成对等边界。同一 P 完成组合契约、独立 Python 参照、生产 scalar 与固定层真实权重闭环，交付新残差、供下一子层使用的 pre 系数及本次实际消费的当前 KV；历史仍由调用方提供和管理，不扩成完整 block、缓存系统或压缩注意力。

## 验收

- [x] **前置与组合契约审议**：继承既有组件已通过证据，不重跑前置验收。新增输入、接线、数值域与存储/环境契约唯一见 [SWA_SUBLAYER](../docs/SWA_SUBLAYER.md)，取舍见 D0035；用户本次审议通过契约与决策，进入独立 Python 参照阶段。
- [x] **独立组合参照**：已交付 SWA_SUBLAYER §2～§3 的普通/trace 共核心参照及新增边界验证，实际复用既有 mHC/RMSNorm 与纯 SWA，以独立期望核对接缝而非被测包装自身重算；用户本次审议通过参照与阶段证据，进入生产阶段。
- [x] **生产入口与同核心观测**：交付 SWA_SUBLAYER §4 的完整模型生产 scalar、必要构建接线及公共消费者，直接对照上一级组合参照。同次边界观测及数值核心复用已验证，生产阶段获人工批准。
- [x] **联合预检、资源与统一提交**：按 SWA_SUBLAYER §3～§4 完成全参数预检、稳定载荷、容量/计数、跨组件别名、输入不变及尾部保护，覆盖外部拒绝、中间运行及适用认证失败。统一提交、嵌套暂存分离、资源及环境保证经新入口验证并获审议，证据边界见下。
- [x] **组合数值域与错误检出**：依 SWA_SUBLAYER §1～§2 完成初始/非默认 pre、残差拷贝、位置/历史透传及新增有限域接缝验证。错 pre、残差、归一化、中间量及返回值以同例正确基线和完成求值后的差异检出，提前 KV 交付以失败存储不变性核对；不以拒绝代替数值检出，不修改旧 oracle。
- [x] **固定层真实权重组合**：依 SWA_SUBLAYER §5 完成 layers.0 注意力与 hc/norm 字节绑定、身份和实际新组合验证。人工残差/pre/历史进入子层，三个正式结果及全部边界对照一次新参照；工作树阶段获批准，独立干净检出的正式 CLI 组合通过，证据见下。
- [x] **增量复现与成本控制**：已提交干净检出、源码目录外完成 ENV-A 的 Debug/Release/core ASan+UBSan 新增增量，无 skip、告警或非预期报告。只运行新增子层、绑定、公共消费与实际受影响范围，不重跑已审参照、旧全量或旧真实验收、不扩大 sanitizer scope；正式真实组合一次参照供普通/观测及多执行器复用，不作性能结论。
- [ ] **治理、知识与人工收尾**：实现走本项短命分支，计算/量化提交携带有效 Oracle；完成严格范围审计、差异格式与修改页引用核对。新增契约、组合参照、生产/真实权重及最终知识处置分别保留人工审议。依 D0011 归档唯一组合契约与选择理由，分别登记覆盖和运行入口，回填 knowledge/followups 并同步 STATUS；提交或阶段合入不替代结项。

## 记录

### 范围与依据

- 前置为 [P0035](p0035-mhc-rmsnorm-oracle.md)、[P0036](p0036-mhc-rmsnorm-scalar.md) 的 mHC/RMSNorm 与 [P0042](p0042-swa-attention-closure.md) 的纯 SWA 单步组合，均已结项；[P0037](p0037-ffn-sublayer-closure.md) 为半层组合先例，本项不接收其遗留义务。模型事实只引用 [MODEL](../docs/MODEL.md)，环境为 [BUILD §1](../docs/BUILD.md#1-支持环境) ENV-A。
- 唯一组合契约见 [SWA_SUBLAYER](../docs/SWA_SUBLAYER.md)，取舍见 [D0035](decisions/d0035-swa-sublayer-composition.md)，既有规则只链接 MHC/SWA_ATTENTION。契约、参照及生产工作树证据均已获批准；提交已审实现后执行独立干净增量与正式真实组合，阶段合入不替代最终结项。
- 范围外：压缩/Indexer/top-k 与相关 FP4、跨层共享、缓存生命周期/持久化、调度、多 token/query/batch/prefill、完整 block/模型、embedding/head、Engram/DSpark/多模态、生产加载器/新 pack、SIMD/CUDA/多卡及性能优化。不承接 P0005、CI 或 bench，不改只读镜像、冻结工件或手工修改 VERSION。
- 知识去向：SWA_SUBLAYER 承载唯一组合契约，D0035 只记理由；各入口覆盖与运行路由已登记 MODEL §4、BUILD §7，状态只归 P/STATUS。最终知识处置待人工审议，knowledge 保持 pending。

### 最终证据

- 已审参照，ENV-A：`ref/swa_sublayer.py` 与独立期望/接缝测试 26/26 通过，审阅补强后定向 1/1 通过；Debug CTest 1/1，Release 同入口注册复用结果，无 C++ 构建或旧套件复跑。源码窗口稳定、dirty=true；证据在 `scratch/p0043-reference/final-1792733335361981204/` 的 `report-reconciled.json`（SHA-256 `37b17ca581bce92e07fa169b987a87706b1d14a01061de92395cc54570477920`）及 `review-delta.json`（`45561eeaa0841795f6972fc775ecddf589d83dd60b12d598995014a93ceafb64`）。原 CTest 摘要解析误判已据日志修正，未重复求值。
- 已提交干净增量，ENV-A：实现 `a8f0f1af52a95fdcfdc654a09aa41d7134161c89` 经 `git clone --no-local --no-checkout` 独立 detached 检出到 `/tmp/p0043-clean-s3rchm5r/repo`，三个构建目录均在源码外。四个新增目标及依赖构建无告警；公共消费、存储/失败、环境及编译选项 Debug/Release/core ASan+UBSan 分别 5/5、5/5、4/4 通过；三个配置共用一次 Python 驱动，生产对照/协议/控制 10/10（含两个非数值驱动控制例）、合成绑定 21/21 通过。起止 dirty=false，434 个跟踪文件逐字节匹配提交 blob，指纹及十二个执行器身份稳定；17 条命令无测试 skip、告警或 sanitizer 报告。报告 `scratch/p0043-clean/formal-1792744721020496158/report.json`，SHA-256 `9b90ae0fc1845442063d670c6b1de64f592394b213f2f217ee600a8e994a50fb`。
- 生产证据覆盖联合预检、有效前缀/完整结果范围别名、失败 KV/残差/观测不交付、next_pre、无分配及完整 MXCSR。collapsed/normalized/hidden 拒绝由实际组件链检出；最终 post Inf 仅为真实 hc_post 的受控系数组件边界，不称子层全链可达。私有预算耗尽仅覆盖 SWA 指数认证，不外推 mHC/RMSNorm/RoPE。旧参照、数值语义和冻结工件不变。
- 正式真实组合，ENV-A：同一独立干净检出经正式 CLI 绑定快照 `2cba9e42` 的层 0 十七原始张量；wo_a 生产转换 33554432 个 BF16 全量对照通过。人工残差/非默认 pre/历史在 p=65 实际进入新子层，一次新参照供 Debug/Release 普通/观测复用，156736 项比较通过。报告同目录 `formal-swa-sublayer.json`，SHA-256 `5ae995c6432b6d923505cea0977bf2ae17988ac8a4f3617e4b2343f03a4b0caa`；formal_clean、dirty=false、无期望缓存，原始/转换载荷、102 源文件/21 模块及两执行器身份窗口稳定。不证明真实模型激活或缓存轨迹。
- 实现、测试、绑定与正式证据独立审阅无阻塞；34 份命令日志、提交 blob、模块及执行器身份逐项核对。旧工作树/失败与中止日志保留于 `scratch/p0043-production/`，不计作正式证据；本次继承已审实现，不重跑旧套件。ASan CTest runtime 及编译标志检查子进程继承 libasan；Python 数值驱动不预加载，仅为其指定 ASan C++ 子进程前置 libasan，不关闭检查或修改系统配置。

### 评审处置

- 2026-10-23：用户确认范围并授权起草，登记 draft，保留各阶段人工关口。
- 2026-10-23：用户批准 P 并要求推进，转 active、建立本项分支，提交契约与 D0035 审议稿。
- 2026-10-23：用户批准契约与 D0035，D 转 accepted，进入参照；参照审议仍先于生产编码。
- 2026-10-23：用户批准参照与 26/26、定向 1/1 证据，进入生产及真实权重组合。
- 2026-10-23：用户批准生产及工作树证据并要求下一步，提交已审实现，推进独立干净增量、正式真实组合与通过后的阶段合入；最终知识处置和结项仍保留人工审议。

### 提交

- `a8f0f1a`：已审契约、参照、生产及固定层工具/验证入库，携带有效 Oracle；VERSION 保持 0.1.42。
- `1b2b1c4`：归档独立干净增量与正式真实组合，保留最终人工关口。
- 本次 `--no-ff` 阶段合入将 VERSION 从 0.1.42 递增至 0.1.43；实现保持 `a8f0f1a` 不变，仅同步合入簿记，P 保持 active、knowledge pending。

## 收尾

- 验收或停止依据：active；契约、参照及生产已获人工批准，`a8f0f1a` 的独立干净增量、正式真实组合及证据核验通过，已阶段合入 main；最终知识处置与结项仍待人工审议，不以合并替代。
- 知识处置：pending；契约、参照/生产/绑定覆盖与运行入口已归档，最终知识处置仍待人工审议。
- 剩余义务：本项约定交付仍由本项承接，尚未安排对外移交，followups 为空；P0005 等既有范围外工作不变。
