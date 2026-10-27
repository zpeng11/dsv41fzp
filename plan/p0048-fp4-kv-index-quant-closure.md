---
id: P0048
title: 建立压缩 KV 与 Indexer Q/K 的 FP4 动态量化独立参照及生产 scalar
status: completed
created: 2026-10-27
updated: 2026-10-27
knowledge: updated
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
- [x] **数值、分组与错误检出**：覆盖全零与正负零、非零低幅度组、BF16 次正规、scale 边界/超域、E2M1 中点及两侧、饱和端点、多组独立 scale、nibble 顺序与跨组边界。错配置、分组/打包、scale 舍入和零符号等适用变体，须在正确基线下完成错误求值并产生数值或阶段位差异；重建检查对契约域内可区分错误负责，不伪造不可达舍入。拒绝、崩溃或执行器故障不算数值检出，随机仅作补充。
- [x] **生产与联合边界**：契约 §4 的 scalar、公共消费及必要观测已交付，新增三配置工作树验证与真实生产变体通过，证据见下、覆盖归 MODEL §4；用户本次审议通过生产、证据及限定，进入提交后独立干净验证。
- [x] **增量复现与成本控制**：已提交的独立干净检出、源码外 ENV-A 三配置新增入口与编译选项检查通过，无 skip、告警或非预期 sanitizer 报告，证据见下；继承已审参照与生产变体，不重跑旧全量/真实权重/旧证明。用户本次最终审议接受干净证据及成本限定，本项无新增权重绑定或性能门槛。
- [x] **治理、知识与人工收尾**：本项短命分支及有效 Oracle 成立，已完成合入前严格范围、格式及引用检查；按 --no-ff 合入，VERSION 仅随合并递增 patch。用户本次最终审议接受证据、限定及知识处置，依 D0011 回填 knowledge updated、followups 并同提交同步 STATUS，据此结项，不以合入替代验收。

## 记录

### 范围与依据

- 接续已结项的 [P0047](p0047-two-layer-forward-closure.md)，无遗留移交，遵守 [D0039](decisions/d0039-two-layer-forward-composition.md) 的非逐层包装边界。模型/验证链见 [MODEL](../docs/MODEL.md)，环境见 [BUILD §1](../docs/BUILD.md#1-支持环境)，格式/反量化复用 [QUANT](../docs/QUANT.md)，不扩大旧 [ACTQUANT](../docs/ACTQUANT.md)。
- 官方阶段见只读 `inference/kernel.py:22–38,127–204`，消费者见 `model.py:537–552,739–763`；范围仅固定双配置单行量化与既有 BF16 重建组合。范围外：Compressor/Indexer 计算和状态、RoPE/attention/整层接线、缓存/token/hash、加载器/pack、完整模型/生成/batch/prefill、GPU/SIMD/多卡与性能；P0005/CI/bench 不变，不改只读镜像或冻结工件，不声明 minor 里程碑。
- D0011 路由：数值/接口唯一归 [FP4_ACTQUANT](../docs/FP4_ACTQUANT.md)，理由归 [D0040](decisions/d0040-fp4-kv-index-quant-numerics.md)，覆盖归 MODEL §4，运行归 BUILD §7；P/STATUS 仅记录过程、证据和状态。用户本次最终审议接受既有归档及知识处置，不新增重复正文。

### 最终证据

- 独立参照，ENV-A：34/34，无 skip；228 源文件稳定。Debug/Release 同入口只执行一次，两个 sanitizer scope 不注册；驱动 error/skip/真实无匹配退出 1/1/2。综合 `scratch/p0048-reference/reconciled-reference.json`，SHA-256 `a78b2c25c1088336f241ea73e4d3ec47b1a6bbcc06e4fefeecfc4b38f90e8b8e`，含最终报告、9 命令/18 日志、独立期望/探针及身份指针；dirty=true、非 formal_clean，用户已接受参照及覆盖。
- 生产工作树，ENV-A：Debug/Release/quant ASan+UBSan 各新增入口 5/5（parity 9/9、harness 5/5），三配置编译选项通过，无 skip、告警或非预期报告；Release 实际源码变体 10/10 只认可完成求值后的数值/阶段检出。综合 `scratch/p0048-production/reconciled-production.json`，SHA-256 `f79c5fad387ea4bd2a2da6a900e50f02d140b0282d2b6d8ecc6ed6bc877aa58b`，含314源文件/12执行器及库、完整窗和单夹具修复窗的34命令/68日志与身份；用户已接受生产及覆盖。
- 前期三个仅改 trace 的变体已改为实际算术并重跑新增套件；ASan 主体前预载冲突经子进程隔离解决，scales/input 别名夹具单点修正后仅重跑三配置合同。fake/stub、开发预跑、未封存 stdout 的前置探针与被取代窗均另列，不冒称正式证据或全程零冗余。独立审阅无剩余阻塞；覆盖/环境限定唯一归 MODEL §4，浮点环境不外推既有重建组合。
- 独立干净增量，ENV-A：`c64a3a1` 经 `git clone --no-local --no-checkout` detached 到 `/tmp/p0048-clean-10l_z41r/repo`，源码外三配置各新增入口5/5（parity9/9、harness5/5）及编译选项通过，无 skip、告警或非预期 sanitizer 报告。522跟踪文件逐字节匹配提交且起止clean，314受测源文件匹配已审实现，12执行器/库起止稳定；37命令/74日志。报告 `scratch/p0048-clean/verified-1793068285927743121/report.json`，SHA-256 `cd1c3215807e02681356f6877e8f541ba319dcdd98e4682d523c440a8b51d152`；formal_clean、dirty=false。只运行新增生产与编译选项，继承已审参照/生产变体，未重跑旧长验证；ASan预载仅作用指定C++子进程。独立只读审计无阻塞，摘要 `scratch/p0048-clean/audit-summary.json`；入口按 CTest 登记 argv 直接运行，非完整 CTest 调度回归，完整继承环境未封存，不重算数值。

### 评审处置

- 2026-10-27：用户同意下一项的 FP4 动态量化范围并要求起草 P；登记 draft。
- 2026-10-27：用户审议同意 P 范围，要求依既定文档减负原则继续推进；转 active，按 D0011 精简 P 并起草契约/D0040，契约及后续人工关口保留。
- 2026-10-27：用户审议同意契约及 D0040，D 转 accepted，建立本项实现分支并进入独立参照与新增验证；生产及最终人工关口保留。
- 2026-10-27：用户审议同意独立参照、34 项新增验证与覆盖限定，进入生产 scalar、公共消费与新增生产验证；生产及最终人工关口保留。
- 2026-10-27：用户审议通过生产 scalar、工作树三配置增量及覆盖限定并要求推进下一步；提交已审实现，进入独立干净三配置增量，最终人工验收与知识处置关口保留。
- 2026-10-27：用户最终审议通过干净证据、知识处置与合入并要求推进；按 --no-ff 合入 main，patch 递增，同步 STATUS 与 completed/knowledge updated，不重跑已审测试。

### 提交

- `c64a3a1`：已审契约、参照、生产、公共消费及新增验证，携带有效 Oracle；VERSION 保持 0.1.47。
- `c5972c4`：归档独立干净增量并同步状态，受测实现不变，当时保留最终人工关口。
- 本次 `Merge P0048`：--no-ff 合入 main，同时登记最终批准与结项，VERSION 由 0.1.47 递增至 0.1.48；相对已审分支仅 VERSION 与 P/STATUS 簿记变化。

## 收尾

- 验收或停止依据：用户本次最终审议通过；契约、参照、生产与 `c64a3a1` 的独立干净三配置新增验证均已完成，证据审计无阻塞。合入不改变受测实现，不重复数值验证；实际覆盖与限定见 MODEL §4，不推定真实激活/缓存、Compressor/Indexer、完整模型、GPU 或性能成立。
- 知识处置：updated；数值/接口唯一归 [FP4_ACTQUANT](../docs/FP4_ACTQUANT.md)，理由归 [D0040](decisions/d0040-fp4-kv-index-quant-numerics.md)，实际覆盖归 [MODEL §4](../docs/MODEL.md#4-精确性链条)，运行入口归 [BUILD §7](../docs/BUILD.md#7-测试清单)。用户本次接受归档与知识处置，无需重复正文。
- 剩余义务：无本项遗留或对外移交义务，followups 为空；压缩与索引消费者、真实路径及优化均为独立范围外方向，不作为本项欠账，P0005 等工作不变。
