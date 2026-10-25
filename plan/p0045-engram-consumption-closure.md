---
id: P0045
title: 建立显式行号输入上的 layer.1 单 token Engram 消费参照、生产 scalar 与真实权重闭环
status: active
created: 2026-10-25
updated: 2026-10-25
knowledge: pending
docs: [docs/ENGRAM.md, docs/MODEL.md, docs/QUANT.md, docs/COMPUTE.md, docs/MHC.md, docs/ROUTER.md, docs/SPARSE_ATTENTION.md, docs/BUILD.md]
bench: []
decisions: [D0011, D0037]
followups: []
---

## 意图

接续 P0044 的首层完整纯 SWA Block 闭环，优先补齐 layer.1 在 Block 前尚缺的 Engram 消费组件。成功交付是在显式有序行号、对应行材料与残差输入上，贯通行反量化、wkv 投影、门控与残差更新的独立 Python 参照、同契约生产 scalar 和固定层真实权重证据。只证明消费端，不把真实表行等同于真实 token 选择，不扩成 layer.1 完整 Block 或有状态推理引擎。

## 验收

- [x] **前置与消费契约审议**：继承既有组件证据，不重跑前置验收。唯一新增契约见 [ENGRAM](../docs/ENGRAM.md)，选择理由见 [D0037](decisions/d0037-engram-consumption.md)；用户本次审议通过，进入独立参照编码。
- [x] **独立消费参照**：交付 ENGRAM §2～§3 的普通/trace 共核心参照，实际复用既有组件。独立期望及新增验证综合 30 项通过，覆盖限定和证据见下；用户本次批准参照阶段，进入生产，不将受控探针外推为完整真实权重数值成立。
- [ ] **数值边界与错误检出**：按已审契约覆盖行序与 scale 配对、拼接布局、key/value 拆分、逐残差副本归一化、q_weight/k_weight 消费、归约及舍入落点、带符号平方根/钳位/sigmoid、共享 value 广播和最终 BF16 更新。包含正负零、钳位邻域及适用非有限/认证失败；错误计算须在同例正确基线下完成求值并产生约定观测或结果差异，不以参数拒绝或执行器故障替代数值检出，不修改旧 oracle。
- [x] **生产入口与同核心观测**：交付 ENGRAM §4 的完整模型生产 scalar、构建接线及公共消费者，直接对照上一级 Engram 参照；普通/观测共核心及同次阶段已验证，生产实现与工作树证据获用户本次审议通过。
- [x] **预检、存储与资源**：依 ENGRAM §3～§4 完成联合预检、跨组件别名、输入/尾部保护、外部拒绝零修改、运行/认证失败不交付、成功后提交及资源/环境验证；覆盖限定见下，用户本次通过工作树证据，正式干净复现继续推进。
- [ ] **固定层真实权重消费**：交付 ENGRAM §5 的绑定工具与测试专用执行器，独立核对实际 loader 的行号/列序、weight-scale 同行字节配对和全部必要载荷身份。完整模型形状下，同一人工输入贯通全部阶段，正式结果与全部约定接缝对照一次新参照；报告及缺材料/故障退出符合该节，不能用小尺寸或受控探针替代。
- [ ] **增量复现与成本控制**：合成验证与静态审阅稳定、生产经人工审议后，在已提交干净检出及源码目录外完成 ENV-A 的 Debug/Release/core ASan+UBSan 适用新增增量，无 skip、告警或非预期报告，不扩大 sanitizer scope。只运行新增消费、绑定、公共消费及实际受影响回归，不重跑旧全量或旧昂贵真实验收；正式真实消费集中运行，同输入的一次新参照供普通/观测及多执行器复用，有效性问题说明影响后定向补证。不设性能门槛，不据运行成本作性能结论。
- [ ] **治理、知识与人工收尾**：实现走本项短命分支，计算/量化提交携带有效 Oracle；严格仓库纪律、差异格式和修改页引用检查通过。契约、参照、生产及最终正式证据与知识处置分别保留人工关口，提交或阶段合入不代替批准。依 D0011 归档唯一新增契约、选择理由、覆盖与运行入口，回填 knowledge/followups 并同步 STATUS 后结项。

## 记录

### 范围与依据

- 阶段承接为 [P0044](p0044-swa-block-closure.md)，其无遗留义务移交；消费组件前置为 [P0011](p0011-quant-dequant-scalar.md) 的 Engram 行反量化及 [P0038](p0038-attention-projection-closure.md) 的单 token FP8 矩阵投影，不以 token embedding、多步 decode 或 layer.1 Block 组合作为前置。模型事实只引用 [MODEL](../docs/MODEL.md) §2.6，环境限 [BUILD §1](../docs/BUILD.md#1-支持环境) ENV-A；既有组件规则引用 [QUANT](../docs/QUANT.md)、[COMPUTE](../docs/COMPUTE.md)。
- 唯一新增契约、官方来源及行号责任见 [ENGRAM](../docs/ENGRAM.md)，取舍见 [D0037](decisions/d0037-engram-consumption.md)。契约与决策已获人工批准；独立参照与新增验证已获人工批准；生产 scalar、工作树增量及固定层绑定工具已获本次人工批准；提交已审实现后推进独立干净增量与正式真实消费，最终知识处置和结项仍保留人工审议。内容遵循 D0011，既有规则只链接，P 只保留验收方法与过程指针。
- 范围外：tokenizer、压缩词表/token_map、哈希乘子与素数表生成、token→hash 算法、压缩 id 会话缓存；layer.1 完整 Block、layer.14/其他层及完整模型；embedding/head、多步 decode、缓存所有权与生命周期、多 token/query/batch/prefill、跨层共享/CED；Compressor/Indexer/top-k 及相关 FP4 动态量化；多模态掩码流水线、DSpark、表预取、生产加载器/新 pack、SIMD/CUDA/多卡、融合与性能优化。不承接 P0005、CI 或 bench 工作流，不改只读镜像、冻结工件或既有已验收语义，不手工修改 VERSION，不声明 minor 里程碑。
- 知识去向：ENGRAM 承载唯一新增规则，D0037 只记理由；实际交付后向 MODEL §4 登记覆盖、BUILD §7 登记运行入口，状态只归 P/STATUS。knowledge 保持 pending，范围外方向不自动成为本项欠账；实际移交须另立接收 P 并回填 followups。

### 最终证据

- 已审参照，ENV-A：`ref/engram.py` 与独立期望/新增驱动综合 30 项通过（首轮 26 + 定向补证 4，旧方法 AST 一致）；Debug/Release 同一 Python 注册复用一次数值结果，sanitizer scope 不注册参照，驱动 error/skip/无匹配退出 1/1/2。覆盖小尺寸真实组件链、完整形状受控接线、13 类接线变体及 clamp/强消去/有限 qk 溢出等接缝；最终 BF16 Inf 未证明成功全链可达。仅新组合隔离旧反量化调用的 DAZ 敏感载体并合并 sticky 恢复环境，真实次正规行回归通过，旧 oracle 不变。报告 `scratch/p0045-reference/reconciled.json`，SHA-256 `8d22031dd8e6a5b61261a65b63b4d1a98ca248bf91981dfffd662b6b20fb66ac`；用户本次批准参照阶段。
- 生产工作树，ENV-A：源码外构建四个新增目标及依赖，Debug/Release/core ASan+UBSan 无告警；公共完整形状消费、契约/环境及编译选项各 4/4。生产对照驱动跨三执行器 12/12（含两个驱动控制例），合成绑定跨三执行器 11/11；两个 Python 驱动各一次，直接上级参照按输入复用，无旧套件或真实权重运行。11 条命令通过，472 个源码文件及六个执行器起止身份稳定，无测试 skip 或非预期 sanitizer 报告。
- 生产覆盖联合元数据/全内容预检、五个工作区及全部观测容量/别名、PROT_NONE 读前拒绝、尾部保护、运行/认证失败不交付、成功无分配与完整 MXCSR。地址末端溢出直接测普通路径，PROT_NONE 分别测普通/观测，不泛称全拒绝类双路穷举。完整形状消费者为合成权重；数值 parity 为同核心小尺寸，不替代完整真实层。绑定合成已核实际 loader 同行字节、尾行/重复、dtype/区间、协议/执行器故障及身份漂移，正式真实组仍待后续。
- 报告 `scratch/p0045-production/worktree-1792912479602396949/report.json`，SHA-256 `21b0be6c8430a5b5106cf35ed6194ee621a077191e69e99e5b8f849bf164f5f9`，保存 22 份命令日志、源码及执行器身份。证据为 production_worktree、dirty=true、非 formal_clean；ASan 只预载指定 C++ 测试/子进程，Python、CTest 与编译器不预载。初期绑定执行器编译/告警、拒绝协议及无效 alias 夹具问题均在该稳定窗口前修复；不称初轮全过，修复未改生产核心或已审参照。核心、C++ 存储验证、scalar 协议及绑定身份链独立审阅均无剩余阻塞，生产及工作树证据获用户本次批准。

### 评审处置

- 2026-10-25：用户同意 Engram 消费链范围并授权起草 P；登记 draft，保留契约、参照、生产及最终验收的人工关口。
- 2026-10-25：用户批准本 P 并要求按文档减负原则推进；转 active、建立本项分支，形成 ENGRAM 与 D0037 审议稿，验收条件保持原范围并改为链接唯一契约。
- 2026-10-25：用户审议通过 ENGRAM 契约与 D0037 并要求继续；D0037 转 accepted，进入独立参照，参照审议仍先于生产编码。
- 2026-10-25：参照交付后，用户要求继续推进实现；据此通过参照阶段，进入生产 scalar、工作树增量及绑定工具实现，生产与最终验收仍保留人工关口。
- 2026-10-25：用户审议同意生产实现与工作树证据并要求继续；提交已审实现，推进独立干净增量、正式真实消费及通过后的阶段合入，最终知识处置和结项仍保留人工审议。

### 提交

- 本次提交已审契约、参照、生产、绑定工具及验证，携带有效 Oracle；VERSION 保持 0.1.44，正式干净证据另记。

## 收尾

- 验收或停止依据：待实施及最终人工审议后填写。
- 知识处置：pending；待新增契约、决策、覆盖与运行入口归档并经人工审议。
- 剩余义务：待收尾核对；当前无接收或移交义务，followups 为空。
