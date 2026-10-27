---
id: P0049
title: 建立 ratio-2 Compressor 单 token 独立参照、生产 scalar 与 layer.2 真实权重闭环
status: completed
created: 2026-10-27
updated: 2026-10-27
knowledge: updated
docs: [docs/COMPRESSOR.md, docs/MODEL.md, docs/BUILD.md, docs/MHC.md]
bench: []
decisions: [D0011, D0039, D0041]
followups: []
---

## 意图

接续已结项的 P0048，为首个 Full 层补齐压缩 latent 的生产者，而非继续增加固定层包装。固定模型形状、ratio=2、文本单 token 路径，在同一 P 内完成独立参照、生产 scalar 和 layer.2 真实权重闭环；交付 RoPE 前 latent 及显式跨步状态，不以本项成立推定 CSA2 或 layer.2 整层成立。

## 验收

- [x] **契约审议**：[COMPRESSOR §1～§4](../docs/COMPRESSOR.md) 与 [D0041](decisions/d0041-compressor-numerics-state.md) 已获用户审议，进入独立参照阶段。继承既有组件和构建证据，不重跑前置验收，不由 CPU 契约推定官方 GPU 位等价。
- [x] **独立参照与期望**：COMPRESSOR §2～§3 的共核心参照、必要接缝及 36 项新增验证已交付，证据与限定见下、覆盖归 MODEL §4；用户本次审议同意参照与覆盖，进入生产实现，不开放通用 prefill。
- [x] **数值、状态与错误检出**：覆盖初始化、位置/相位拒绝、极端门分数、零与舍入边界，以及失败后的状态/结果不变；阶段舍入、池化轴、槽位/完成时机等适用错误须在正确基线下完成错误求值并产生数值或状态差异，拒绝、崩溃和执行器故障不算数值检出。
- [x] **生产与联合边界**：COMPRESSOR §4 的完整模型形状 scalar、公共消费、同核心观测与工作树三配置增量已交付，证据与限定见下、覆盖归 MODEL §4；用户本次审议同意生产、证据及覆盖限定，进入真实权重绑定阶段。
- [x] **真实权重闭环**：依 COMPRESSOR §5 同快照绑定 layer.2 三张量，核对 BF16 存储与运行时 FP32 拓宽；正式状态跨步实际传递，逐字段比较与身份/日志完整，缺材料或故障非零退出、不 skip、不拼接旧报告。
- [x] **增量复现与成本控制**：ENV-A 新增入口三配置、编译选项及独立干净检出通过，无 skip、告警或非预期 sanitizer 报告；正式真实权重证据 formal_clean、dirty=false 且运行窗口身份稳定。只跑本项新增验证及实际修改影响的直接回归，旧全量/长验证和已封存同阶段证明不重跑；新真实组合在合成与静态审阅稳定后集中运行，同输入参照供普通/trace 和多执行器复用。干净证据及成本限定经最终人工审议。
- [x] **治理、知识与人工收尾**：实现走本项短命分支、提交带有效 Oracle，合入前严格仓库检查；最终人工验收、知识处置及合入获准后按 --no-ff 合入，VERSION 仅随合并递增 patch，同提交同步 P/STATUS。依 D0011 归档，不以测试通过、文档存在或合入代替人工关口。

## 记录

### 范围与依据

- 前置 [P0047](p0047-two-layer-forward-closure.md)、[P0048](p0048-fp4-kv-index-quant-closure.md) 已结项，无遗留移交；遵守 [D0039](decisions/d0039-two-layer-forward-composition.md) 的非逐层包装边界。模型/格式、环境与既有 RMSNorm 分别引用 [MODEL](../docs/MODEL.md)、[BUILD §1](../docs/BUILD.md#1-支持环境) ENV-A、[MHC](../docs/MHC.md)。官方来源及绑定规则唯一见 COMPRESSOR。
- 本项止于 pre-RoPE latent 和 Compressor 不完整组状态。范围外：Indexer/top-k/候选池，RoPE/FP4 消费/KV 发布与持久缓存，CSA2/整层/多层包装，任意 ratio/batch/通用 prefill、加载器/pack、GPU/SIMD/多卡与性能。P0005/CI/bench 不变，只读镜像与冻结工件不变，不声明 minor 里程碑。
- D0011 路由：数值/状态/接口唯一归 COMPRESSOR，理由归 D0041，实际覆盖归 MODEL §4，运行归 BUILD §7；后两者仅实际交付后登记。P/STATUS 只留过程、验收与证据指针，不复制公式、接口和组件内部轨迹。

### 最终证据

- 独立参照，ENV-A：36/36，无 skip；源码外核对正常 Debug/Release 的同一 CTest Python argv 后只执行一次新增套件，两个 sanitizer scope 均未注册，无 C++ build。真实无匹配退出 2，共享驱动的 error/skip 非零负控通过；九类实际算术/接线错误完成求值并与独立错误期望及正确基线比较。报告 `scratch/p0049-reference/verified-1793074221570586665/report.json`，SHA-256 `c5d4d45aaee656b4233202560a4fd297fc4721d2a110b21bd67bc5c056ca3796`；341 源文件起止稳定，19 命令/38 日志，dirty=true、非 formal_clean。只运行本项新增验证，未重跑旧全量、旧非线性证明或真实权重。
- 参照实现及测试/期望独立只读审阅无剩余阻塞；受测文件身份一致。开发夹具的位宽、未使用分数和防读包装错误已在最终窗前修正；尾部与终点成功返回补例纳入本次 36 项。开发定向三套日志另存 `scratch/p0049-reference/development-{combination,contract,environment}.*.log`，不冒称全部求值零冗余。覆盖及限定唯一归 MODEL §4，Python 环境与快照代表类不外推全域；用户本次审议接受参照、证据及覆盖限定。综合 `scratch/p0049-reference/reconciled-reference.json`，SHA-256 `d64f0557a40725b391fd22a0e23d627b008045e8ad320964ce47d0b40934a475`；严格工作树条目检查 E=0/W=0/I=0、六页 369 条本地引用及格式检查通过，窗后仅文档路由/簿记变化。

- 生产工作树，ENV-A：Debug/Release/core ASan+UBSan 各新增 6/6 入口有效通过（parity 8 项、contract 对照 4 项、harness 6 项），三配置编译选项检查通过；最终有效日志无 skip、编译告警或非预期 sanitizer 报告。Release 实际源码变体 6/6 仅认可完成求值后的数值检出。综合 `scratch/p0049-production/reconciled-production.json`，SHA-256 `b752aabbb6169765fa8f7b74d87188fc5237eddf2b726ea5c69b18b11f85f812`，含 350 源文件、三配置执行器/库身份、原窗及定向补证、134 条命令输出日志指纹；dirty=true、非 formal_clean，未执行真实权重或旧测试。
- 公共消费的零符号期望、测试夹具编译/有效前缀与运行域期望、nested ASan/部分无匹配筛选及合同保护断言均已修正。只按影响补 consumer/contract/environment 或 harness 单项，已过数值对照与未改实现不重跑；原失败窗保留，不冒称单次全窗通过或零冗余。核心、执行器/驱动与合同三路独立只读审阅无剩余阻塞；最终严格工作树条目检查 E=0/W=0/I=0、六页 373 条本地引用及格式检查通过，证据后数值/构建源码无变化。生产、真实权重及最终人工关口保留，覆盖限定唯一归 MODEL §4。

- checkpoint 工作树，ENV-A：新增验证三配置有效覆盖各 24 项；Release/core ASan 各完整通过，Debug 复用未改 23 项并定向补验修正后的非 UTF-8 夹具。编译选项、无匹配/部分无匹配/error/skip 与 CLI 缺材料/脏树 formal 负控通过；最终有效日志无 skip、编译告警或非预期 sanitizer 报告。独立只读评审及修复复核无剩余阻塞，数值内核与已审生产源文件身份不变；开发失败与补证完整保留，不冒称单次全窗或零冗余。
- 同快照 layer.2 真实对照，ENV-A：一次新参照共五步，复用于三执行器的普通/trace 六种执行，共 58,368 个原始位值比较一致，正式返回状态贯通两个完整组及 pending 尾部，六进程退出 0 且 stderr 为空；138 源文件、14 身份边界稳定。综合 `scratch/p0049-checkpoint/reconciled-checkpoint.json`，SHA-256 `f3bc8655141cb727319859f9f622859e7882e0d023eea1309d4f2a8a71275ede`；真实报告 `scratch/p0049-checkpoint/real-worktree-1793084194521016448/report.json`，SHA-256 `e3b22e70404dde64a2dcf05c664f2d2cb271e9fc181fe6d0166b29432ebd2a5d`。dirty=true、非 formal_clean；用户本次接受实现、工作树证据及限定，正式干净证据留后续验收，不重跑已审参照/生产变体或旧全量。

- 独立干净增量，ENV-A：实现提交 `86af768` 通过 `git clone --no-local --no-checkout` detached 检出至 `/tmp/p0049-clean-ik78dd70/repo`；三个分离构建目录并发，各新增 7/7 入口及对应编译选项通过（parity 8、contract 对照 4、harness 6、checkpoint 24）。540 跟踪文件逐字节/模式匹配提交，372 受测源文件匹配已审实现；三配置共 21 份执行器/库身份起止稳定，44 命令/88 日志，无 skip、编译告警或非预期 sanitizer 报告。报告 `scratch/p0049-clean/verified-1793085647313732956/report.json`，SHA-256 `5f67314c1f004ee6748343dfce678114e2204f65dabb4482a121364492ab68e8`；formal_clean、dirty=false。
- 正式真实对照复用该干净检出与三执行器，一次新参照五步供普通/trace 六模式复用，58,368 原始位值比较全部一致，运行窗口源码/模块/载荷/执行器身份稳定，六进程退出 0 且 stderr 为空。真实报告 `scratch/p0049-clean/verified-1793085647313732956/formal-checkpoint.json`，SHA-256 `50fd81336cb880c9b7e84835c24ce92fe997dbca132cc21818a812b750faa30f`，formal_clean、dirty=false；仅所测人工输入和位置，不扩大覆盖，实际零/Inf 样本限定归 MODEL §4。只跑本项新增增量，已审独立参照/实际源码变体与旧全量均未重跑；入口采用 CTest 登记 argv/工作目录/环境直跑，不声明全 CTest 调度回归，环境仅封存允许列表覆盖项，不声称完整继承环境已归档。

- 干净证据只读复核及独立审计均通过，无剩余技术阻塞；未复求值数值或读取权重。机械复核摘要 `scratch/p0049-clean/verified-1793085647313732956/audit-summary.json`，SHA-256 `d9b5a298e9df836d168ca7c869e4ab2a9fc45d7c0deb17e1234b1aff2f240cc0`；独立结论转存同目录 `independent-review.json`。实现提交范围严格检查 E=0/W=0/I=0；证据后仅 MODEL 覆盖限定及 P/STATUS 归档变化，不改变受测源码。技术证据通过不代替最终人工审议。

### 评审处置

- 2026-10-27：用户同意 Compressor 范围并要求起草 P；登记 draft。
- 2026-10-27：用户审议同意本 P 范围并要求按既定文档减负原则推进；转 active，起草 COMPRESSOR 与 D0041，进入契约审议关口，其后人工关口保留。
- 2026-10-27：用户审议同意 COMPRESSOR 与 D0041 并要求继续；D 转 accepted，建立本项实现分支，进入独立 Python 参照及新增验证，生产及后续人工关口保留。
- 2026-10-27：用户审议同意独立参照、36 项新增验证及覆盖限定并要求继续；进入 C++ scalar、公共消费及新增生产验证，生产、真实权重及最终人工关口保留。
- 2026-10-27：用户审议同意生产 scalar、公共消费、工作树三配置增量及覆盖限定并要求继续；进入 layer.2 真实权重绑定与验证入口，独立干净证据、真实权重及最终人工关口保留。

- 2026-10-27：用户审议同意 checkpoint 实现、工作树三配置与真实对照，并要求继续且多配置尽可能并行；提交已审实现，进入独立干净三配置增量与 formal 真实对照，知识充分性、最终人工验收及合入关口保留。

- 2026-10-27：用户最终审议同意独立干净三配置、formal_clean 真实证据、成本限定、知识充分性与合入；按 --no-ff 合入 main，在同一合并提交登记 completed/knowledge updated、同步 STATUS 并递增 patch，不重跑已审数值验证。

### 提交

- `86af768`：已审契约、参照、生产及 layer.2 checkpoint 绑定与新增验证，携带有效 Oracle；VERSION 保持 0.1.48，是本次独立干净复现的受测提交。
- `574420d`：补齐 MODEL 实际覆盖及 P/STATUS 干净证据登记，受测实现不变，当时保留 active/knowledge pending 与最终人工关口。
- 本次 `Merge P0049`：--no-ff 合入 main，同时登记最终批准与结项，VERSION 由 0.1.48 递增至 0.1.49；相对已审分支仅 VERSION 与 P/STATUS 簿记变化。

## 收尾

- 验收或停止依据：用户本次最终审议通过；契约、独立参照、生产、checkpoint 绑定与 `86af768` 的独立干净三配置新增验证及 formal_clean 真实对照已完成，独立证据审计无阻塞。合入不改变受测实现，不重复数值验证；实际覆盖与限定见 MODEL §4，不推定真实模型激活、RoPE/FP4/cache/Indexer、完整 K-A3/CSA2/整层、GPU 或性能成立。
- 知识处置：updated；数值/状态/接口唯一归 [COMPRESSOR](../docs/COMPRESSOR.md)，理由归 [D0041](decisions/d0041-compressor-numerics-state.md)，实际覆盖归 [MODEL §4](../docs/MODEL.md#4-精确性链条)，运行入口归 [BUILD §7](../docs/BUILD.md#7-测试清单)。用户本次接受归档、知识充分性与处置，无需新增重复正文。
- 剩余义务：无本项遗留或对外移交义务，followups 为空；未接收前项遗留，后续 RoPE/FP4/cache/Indexer 与 CSA2/整层消费者属于独立范围外方向，不作为本项欠账，P0005 等工作不变。
