---
id: P0048
title: 建立压缩 KV 与 Indexer Q/K 的 FP4 动态量化独立参照及生产 scalar
status: active
created: 2026-10-27
updated: 2026-10-27
knowledge: pending
docs: [docs/FP4_ACTQUANT.md, docs/MODEL.md, docs/QUANT.md, docs/ACTQUANT.md, docs/BUILD.md]
bench: []
decisions: [D0011, D0039, D0040]
followups: []
---

## 意图

接续已结项的 P0047，转向 CSA2 压缩与索引路径所需的基础量化能力，而非继续增加固定层包装。针对模型实际使用的两种 FP4 动态量化配置，在同一 P 内完成数值契约、独立 Python 参照与 C++ scalar，为后续消费者提供可验证的编码、scale 及 BF16 重建语义；不以量化原语成立推定压缩注意力或 layer.2 成立。

## 验收

- [x] **前置与契约审议**：继承已验收的格式、给定 scale 反量化及 CPU 构建证据，不重跑前置验收。[FP4_ACTQUANT §1～§4](../docs/FP4_ACTQUANT.md) 与 [D0040](decisions/d0040-fp4-kv-index-quant-numerics.md) 已获用户审议同意，进入独立参照阶段，后续人工关口不变。
- [x] **独立参照与期望**：契约 §3 的共核心参照与 34 项新增验证已交付，独立期望、重建组合及最终证据见下，覆盖限定归 MODEL §4；用户本次审议同意参照及覆盖，进入生产实现。
- [ ] **数值、分组与错误检出**：覆盖全零与正负零、非零低幅度组、BF16 次正规、scale 边界/超域、E2M1 中点及两侧、饱和端点、多组独立 scale、nibble 顺序与跨组边界。错配置、分组/打包、scale 舍入和零符号等适用变体，须在正确基线下完成错误求值并产生数值或阶段位差异；重建检查对契约域内可区分错误负责，不伪造不可达舍入。拒绝、崩溃或执行器故障不算数值检出，随机仅作补充。
- [x] **生产与联合边界**：契约 §4 的 scalar、公共消费及必要观测已交付，新增三配置工作树验证与真实生产变体通过，证据见下、覆盖归 MODEL §4；用户本次审议通过生产、证据及限定，进入提交后独立干净验证。
- [ ] **增量复现与成本控制**：仅运行新增参照、生产、公共消费、错误检出及实际修改影响的定向回归；已提交干净检出、源码外完成 ENV-A 的 Debug/Release 与既有 quant ASan+UBSan 适用增量，无 skip、编译告警或非预期报告。不重跑旧全量、P0047 双层真实权重或旧数值全域证明；本项无新增权重绑定，不设置 checkpoint 长验证或性能门槛，真实路径贯通留给消费者项。
- [ ] **治理、知识与人工收尾**：实现走本项短命分支，量化提交携带有效 `Oracle:`，合入前完成仓库严格检查、范围审计、格式与修改页引用核对。契约、参照、生产和最终证据/知识处置分别人工审议；依 D0011 路由知识，交付后登记覆盖/运行入口，回填 knowledge/followups 并同步 STATUS。合入与 VERSION 按仓库流程，不以合入代替结项。

## 记录

### 范围与依据

- 当前基线为已结项的 [P0047](p0047-two-layer-forward-closure.md)，无遗留义务移交；[D0039](decisions/d0039-two-layer-forward-composition.md) 限定不沿逐层固定包装路线推进。格式与给定 scale 反量化复用 [QUANT](../docs/QUANT.md)，旧激活量化见 [ACTQUANT](../docs/ACTQUANT.md)，但后者不覆盖本项两种 FP4 scale 生成。模型用途/格式、验证链与环境分别引用 [MODEL §2.4、§2.5](../docs/MODEL.md)、[MODEL §4](../docs/MODEL.md#4-精确性链条) 与 [BUILD §1](../docs/BUILD.md#1-支持环境)。
- 官方阶段来源：只读镜像 `inference/kernel.py:22–38,127–204`；实际消费者为 `inference/model.py:537–552,739–763`。本项验证 BF16 量化后重建语义，不把官方返回 BF16 的参考缓存误作生产已实现紧凑 cache；CPU 数值选择不宣称官方 GPU 逐位等价。
- 范围外：Compressor 投影/门控池化/部分组状态，Indexer 投影/打分/top-k/候选池，RoPE 接线、稀疏注意力与 layer.2/多层组合，长期缓存与共享 KV 管理、token/hash、生产加载器/pack、完整模型及生成循环、多 token/batch/prefill 编排、SIMD/CUDA/多卡、融合与性能优化；不接手 P0005、CI 或 bench 工作流，不改只读镜像与冻结工件，不声明 minor 里程碑。
- D0011 路由：新增规则唯一归 [FP4_ACTQUANT](../docs/FP4_ACTQUANT.md)，理由归 [D0040](decisions/d0040-fp4-kv-index-quant-numerics.md)，二者已获用户批准；实际交付后才更新 MODEL §4 与 BUILD §7，其他契约仅链接。P 只记录验收、过程与证据，STATUS 只记状态。

### 最终证据

- 独立参照，ENV-A：新增 34/34（数值 11、真实数值/阶段错误检出 10、合同 11、环境 1、驱动 1），无 skip；源码外执行，228 源文件起止稳定。正常 Debug/Release 注册同一 Python 命令，只执行一次复用，两个 sanitizer scope 均不注册；驱动 error/skip/真实无匹配退出 1/1/2。最终报告 `scratch/p0048-reference/verified-1793037235592844853/report.json`，SHA-256 `c4c67ca5bc0600d836ba6f0940fc8da24568d0336e2d5d5921e35ce9ef0bf5cf`，含 9 命令/18 原始日志及逐文件身份；dirty=true、非 formal_clean。
- 独立期望用 Fraction 位域、相邻编码搜索及格式距离，不调用被测 helper 造真值；普通/trace 阶段与既有反量化 BF16 重建分别核对。实际覆盖及限定唯一归 MODEL §4；完整 MXCSR 仅检查新量化，不外推旧重建组合。独立核心探针与后续只读审阅未发现剩余阻塞。
- 三项原先只改 trace 的错误检出经自查/评审改为实际运算变体，无匹配改走真实筛选；此前 34/34 窗被取代，最终新增套件已重跑，不称全程零冗余。综合 `scratch/p0048-reference/reconciled-reference.json`，SHA-256 `a78b2c25c1088336f241ea73e4d3ec47b1a6bbcc06e4fefeecfc4b38f90e8b8e`，核对报告/日志/受测源码及开发和独立探针指针，不重算数值。前置未封存 stdout 的探针仍不作验收证据；开发检查和子任务连接中断如实保留，不影响最终身份稳定窗口。

- 生产工作树，ENV-A：源码外 Debug/Release/quant ASan+UBSan 各新增入口 5/5（含公共消费、合同/环境、parity 9/9、harness 5/5），三配置编译选项检查通过，无 skip、编译告警或非预期 sanitizer 报告；另一次 Release 临时生产源码变体 10/10 均完成求值并由数值/阶段差异检出，拒绝/崩溃不计。最终报告 `scratch/p0048-production/verified-1793038337590668821/report.json`，SHA-256 `23a6a5024b8a734434fd2e8f5be43bc40f558482fe8c8e1ac6ecd0c247fa7f8f`；314 源文件与 12 执行器/静态库起止稳定，28 命令/56 日志含原始结果及身份指针，dirty=true、非 formal_clean。
- 首个窗口在 Debug/Release 成功后，ASan 首个消费者因系统预载抢先于运行库、主体前退出 86；未改系统，补驱动对子进程预载后完整新增窗口通过。独立审阅另发现 scales/input 别名夹具同时触发 packed/input，已单点隔离；三配置只重编合同目标并定向通过 contract，报告 `scratch/p0048-production/contract-patch-1793038717567625491/report.json`，SHA-256 `fdf76c1cde5bd91f4b71e08b58e88241e9f32dce6bef21b409ea83941adf7f46`，仅一个测试源文件和三个合同执行器变化，其余证据按身份继承，无剩余审阅阻塞。
- 综合 `scratch/p0048-production/reconciled-production.json`，SHA-256 `f79c5fad387ea4bd2a2da6a900e50f02d140b0282d2b6d8ecc6ed6bc877aa58b`，只读核对最终完整窗与修复窗共 34 条有效命令/68 日志，另核对被取代窗口、源码/执行器及既有 oracle 未变，不重算数值。开发合同夹具修正、fake executor/stub 和预跑另列且不作正式生产证据，不称全程零冗余；覆盖/环境限定唯一见 MODEL §4，生产人工审议及提交后干净验证仍保留。

### 评审处置

- 2026-10-27：用户同意下一项的 FP4 动态量化范围并要求起草 P；登记 draft。
- 2026-10-27：用户审议同意 P 范围，要求依既定文档减负原则继续推进；转 active，按 D0011 精简 P 并起草契约/D0040，契约及后续人工关口保留。
- 2026-10-27：用户审议同意契约及 D0040，D 转 accepted，建立本项实现分支并进入独立参照与新增验证；生产及最终人工关口保留。
- 2026-10-27：用户审议同意独立参照、34 项新增验证与覆盖限定，进入生产 scalar、公共消费与新增生产验证；生产及最终人工关口保留。
- 2026-10-27：用户审议通过生产 scalar、工作树三配置增量及覆盖限定并要求推进下一步；提交已审实现，进入独立干净三配置增量，最终人工验收与知识处置关口保留。

### 提交

- 本次实现提交：已审契约、参照、生产、公共消费及新增验证，携带有效 Oracle；VERSION 保持 0.1.47，提交 SHA 随干净证据回填。

## 收尾

- 验收或停止依据：待完成各阶段交付与最终人工审议后填写。
- 知识处置：pending；归档目标见范围与依据，实际交付后回填。
- 剩余义务：待收尾核对；范围外方向不自动记为本项欠账，确有移交时登记接收 P 并回填 followups。
