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
- [ ] **生产入口与同核心观测**：交付 SWA_SUBLAYER §4 的完整模型生产 scalar、必要构建接线及公共消费者，直接对照上一级组合参照。验证同次边界观测及数值核心复用，不重建上游完整内部轨迹，不以测试侧包装、外部回调或通用 block 框架代替生产入口。
- [ ] **联合预检、资源与统一提交**：按 SWA_SUBLAYER §3～§4 覆盖全参数预检、稳定载荷、容量/计数、跨组件别名、输入不变及尾部保护；分别验证外部拒绝、适用的中间运行与认证失败。核对新残差、下一 pre、当前 KV 和观测的统一提交、嵌套与子层暂存分离、资源及环境保证，不从组件外推或混同 Python/C++ 保证。
- [ ] **组合数值域与错误检出**：依 SWA_SUBLAYER §1～§2 覆盖首层初始 pre、非默认上游 pre、不同残差拷贝、位置/历史透传及各新增有限域接缝。错误接线至少覆盖错用当前 pre、错用或重复残差、遗漏归一化、错误中间量传递、返回错误 pre 与提前交付当前 KV；数值接线错误须有同例正确基线和完成求值后的阶段或输出差异，失败提交另以存储不变性核对，参数拒绝或执行器故障不充当数值检出。不为组合修改旧 oracle。
- [ ] **固定层真实权重组合**：依 SWA_SUBLAYER §5 绑定 layers.0 所需注意力与新增 hc/norm 材料，独立核对新增字节绑定和身份。人工残差、显式 pre 与历史共同进入新子层，核对三个正式结果及全部子层边界，不沿用旧 P0042 输出作新真值；完整证据、失败退出及人工输入/历史的声明边界按该节执行。
- [ ] **增量复现与成本控制**：仅运行新增子层、接缝、读取绑定、公共消费及实际修改影响的定向回归；在已提交干净检出、源码目录外完成 ENV-A 的 Debug/Release 与既有范围内适用 sanitizer 增量，无 skip、告警或非预期报告。不重跑旧全量、量化/非线性全域证明、已审 SWA 或旧独立真实权重验收，不扩大 sanitizer scope。新真实组合在合成验证和静态审阅稳定后集中运行，同输入参照供普通/观测及多执行器复用；有问题仅对受影响范围补证。不设性能门槛，不据运行成本推断引擎性能。
- [ ] **治理、知识与人工收尾**：实现走本项短命分支，计算/量化提交携带有效 Oracle；完成严格范围审计、差异格式与修改页引用核对。新增契约、组合参照、生产/真实权重及最终知识处置分别保留人工审议。依 D0011 归档唯一组合契约与选择理由，分别登记覆盖和运行入口，回填 knowledge/followups 并同步 STATUS；提交或阶段合入不替代结项。

## 记录

### 范围与依据

- 前置为 [P0035](p0035-mhc-rmsnorm-oracle.md)、[P0036](p0036-mhc-rmsnorm-scalar.md) 的 mHC/RMSNorm 与 [P0042](p0042-swa-attention-closure.md) 的纯 SWA 单步组合，均已结项；[P0037](p0037-ffn-sublayer-closure.md) 为半层组合先例，本项不接收其遗留义务。模型事实只引用 [MODEL](../docs/MODEL.md)，环境为 [BUILD §1](../docs/BUILD.md#1-支持环境) ENV-A。
- 唯一组合契约见 [SWA_SUBLAYER](../docs/SWA_SUBLAYER.md)，取舍见 [D0035](decisions/d0035-swa-sublayer-composition.md)，既有规则只链接 MHC/SWA_ATTENTION。契约、参照及生产工作树证据均已获批准；提交已审实现后执行独立干净增量与正式真实组合，阶段合入不替代最终结项。
- 范围外：压缩/Indexer/top-k 与相关 FP4、跨层共享、缓存生命周期/持久化、调度、多 token/query/batch/prefill、完整 block/模型、embedding/head、Engram/DSpark/多模态、生产加载器/新 pack、SIMD/CUDA/多卡及性能优化。不承接 P0005、CI 或 bench，不改只读镜像、冻结工件或手工修改 VERSION。
- 知识去向：SWA_SUBLAYER 承载唯一组合契约，D0035 只记理由；各入口覆盖与运行路由已登记 MODEL §4、BUILD §7，状态只归 P/STATUS。最终知识处置待人工审议，knowledge 保持 pending。

### 最终证据

- 已审参照，ENV-A：`ref/swa_sublayer.py` 与独立期望/接缝测试 26/26 通过，审阅补强后定向 1/1 通过；Debug CTest 1/1，Release 同入口注册复用结果，无 C++ 构建或旧套件复跑。源码窗口稳定、dirty=true；证据在 `scratch/p0043-reference/final-1792733335361981204/` 的 `report-reconciled.json`（SHA-256 `37b17ca581bce92e07fa169b987a87706b1d14a01061de92395cc54570477920`）及 `review-delta.json`（`45561eeaa0841795f6972fc775ecddf589d83dd60b12d598995014a93ceafb64`）。原 CTest 摘要解析误判已据日志修正，未重复求值。
- 生产工作树增量，ENV-A：源码外 `/tmp/p0043-production-skd457wq` 构建四个新增目标及库依赖；公共消费、存储/失败、环境及编译选项 Debug/Release/core ASan+UBSan 分别 5/5、5/5、4/4 通过。三配置共用一次 Python 驱动，生产参照对照/协议/控制 10/10（含两个驱动控制例，非数值覆盖）、合成绑定 21/21 通过。最终命令无 skip、告警或 sanitizer 报告；源码前后指纹及十二个执行器身份稳定。报告 `scratch/p0043-production/incremental-1792739150129518132/report.json`，SHA-256 `b43daa4f1df03453793540ae55ae889474325d8ec8b30624462e69b42ecd4f42`。
- 生产证据覆盖联合预检、有效前缀/完整结果范围别名、失败 KV/残差/观测不交付、next_pre、无分配及完整 MXCSR。collapsed/normalized/hidden 拒绝由实际组件链检出；最终 post Inf 仅为真实 hc_post 的受控系数组件边界，不称子层全链可达。私有预算耗尽仅覆盖 SWA 指数认证，不外推 mHC/RMSNorm/RoPE。旧参照、数值语义和冻结工件不变。
- 固定层真实工作树组合，ENV-A：快照 `2cba9e42` 的层 0 十七原始张量，wo_a 生产转换的 33554432 个 BF16 全量对照通过；人工残差/非默认 pre/历史在 p=65 实际进入新子层。一次新参照供 Debug/Release 普通/观测复用，156736 项比较通过。报告 `scratch/p0043-production/real-worktree-1792739150129518132/real-worktree.json`，SHA-256 `d752ea7fcb117507e3e4a80d5a0041a6d60868a140d874504d115a13821fc932`；原始/转换载荷、源码/模块/执行器身份窗口稳定，标记 stage_worktree_nonformal、dirty=true，不替代已提交干净验收，不证明真实模型激活或缓存轨迹。
- 实现、测试、绑定与最终证据独立审阅无剩余阻塞；434 项历史源码 before/after 一致，十二个执行器及真实组合 102 文件/21 模块身份吻合。Release 曾因测试释放钩子内联告警中止，修复仅隔离 helper、未关诊断；旧窗口的 Debug 环境子进程随之终止、CTest 退出 8，日志保留于 `scratch/p0043-production/incremental-1792738687590852223/`，不计通过。调试矩阵超时亦不计通过；最终三配置已完整执行。ASan 仅在指定 C++ 子进程优先加载 libasan，Python 不预加载、不关闭检查或改系统配置。

### 评审处置

- 2026-10-23：用户同意单 token 纯 SWA Attention 子层参照、生产 scalar 与固定层真实权重组合范围，并授权起草 P；登记 draft，保留契约、参照、生产/真实权重及最终知识处置的人工审议。
- 2026-10-23：用户审议通过 P0043 草案并要求继续推进；转 active，建立 `p0043-swa-attention-sublayer-closure` 分支，形成 SWA_SUBLAYER 与 D0035 审议稿，契约人工关口仍先于参照编码。
- 2026-10-23：用户审议通过 SWA_SUBLAYER 契约与 D0035 并要求继续推进；D0035 转 accepted，进入独立 Python 参照与新增定向验证，参照、生产/真实权重及最终知识处置保留后续人工审议。
- 2026-10-23：用户审议通过已交付参照、独立验证及阶段证据并要求继续推进；参照关口通过，继承 26/26 与定向 1/1 证据，进入生产 scalar、公共消费者及固定层真实权重组合，生产交付与最终收尾仍经人工审议。
- 2026-10-23：用户审议通过生产实现及工作树阶段证据并要求推进下一步；提交已审实现，推进独立干净增量、正式真实组合及通过后的阶段合入，最终知识处置与结项仍保留人工审议。

### 提交

- 本次提交已审契约、参照、生产及固定层工具/验证，携带有效 Oracle；VERSION 保持不变，正式干净证据另行记录。

## 收尾

- 验收或停止依据：active；契约、参照、生产及真实权重工作树阶段已获人工批准，推进已审提交后的独立干净增量和正式真实组合；阶段合入与最终人工收尾尚未完成。
- 知识处置：pending；契约、参照/生产/绑定覆盖与运行入口已归档，最终知识处置仍待人工审议。
- 剩余义务：本项约定交付仍由本项承接，尚未安排对外移交，followups 为空；P0005 等既有范围外工作不变。
