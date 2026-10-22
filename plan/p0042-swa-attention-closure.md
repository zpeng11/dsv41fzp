---
id: P0042
title: 建立显式窗口快照上的单 token 纯 SWA 注意力参照、生产 scalar 与固定层真实权重闭环
status: completed
created: 2026-10-22
updated: 2026-10-22
knowledge: updated
docs: [docs/SWA_ATTENTION.md, docs/ATTENTION_PROJECTION.md, docs/ROPE.md, docs/SPARSE_ATTENTION.md, docs/ACTQUANT.md, docs/QUANT.md, docs/MODEL.md, docs/BUILD.md]
bench: []
decisions: [D0011, D0030, D0031, D0032, D0033, D0034]
followups: []
---

## 意图

接续已结项的 P0038/P0039/P0040/P0041，将已有注意力组件组成可独立调用的纯 SWA 单步主体。本次生成的 KV 经量化回写后实际参与本次注意力，历史由调用方管理，输出止于完整输出投影之后。同一 P 完成组合契约、独立 Python 参照、生产 scalar 与固定层真实权重闭环，不扩成完整 attention 子层或缓存系统。

## 验收

- [x] **前置与组合契约审议**：继承既有组件已通过证据，不重跑前置验收。[SWA_ATTENTION](../docs/SWA_ATTENTION.md) 定义唯一输入/窗口、数值接缝、观测及存储/环境契约，选择理由见 D0034；用户本次审议通过契约及决策，进入参照编码。
- [x] **独立组合参照**：交付 SWA_ATTENTION §3～§4 的普通/trace 共核心参照，逐段消费同次实际结果。复用已验证的 act_quant 与 dequantize_swa，以独立期望核对新增回写落点和接线，不以被测包装自身重算作真值；用户本次审议通过参照及新增边界证据，进入生产阶段。
- [x] **窗口语义与错误检出**：依 SWA_ATTENTION §2 覆盖首 token、窗口未满、满窗及跨窗口边界。漏掉/重复当前行、使用旧行或错误历史顺序、压紧/移动无效槽、绕过 KV 回写、错用正逆 RoPE 位置、遗漏逆旋转及移动 BF16 落点等错误，须在同例正确基线下完成错误求值并产生阶段或输出差异；参数拒绝或执行器故障不计作数值检出。
- [x] **生产入口与同核心观测**：交付 SWA_ATTENTION §5 的完整模型生产 scalar、必要构建接线及公共消费者，直接对照上一级组合参照。普通/观测共核心，记录同次边界及当前 KV 消费关系，不重建上游完整内部轨迹、不复制数值核心，不以测试侧包装或外部回调代替必要计算阶段。
- [x] **联合预检、数值域与提交**：按 SWA_ATTENTION §3～§5 验证位置/历史关系、容量与字节计数、稳定载荷、跨组件别名、只读输入和尾部保护；分别覆盖外部拒绝、中间域与适用认证失败。核对全部正式结果/观测的统一提交、工作区资源及新增成功/失败路径的环境保证；不从组件外推、不为组合修改旧 oracle。
- [x] **固定层真实权重组合**：依 SWA_ATTENTION §6 绑定 layers.0 完整所需权重及 wo_a 转换后载荷，以人工输入/历史窗口核对实际新组合的正式结果和全部边界；当前 KV 必须由本次输入生成并被消费。独立核对绑定字节及身份，保留完整执行证据；缺材料或执行器故障非零退出、不 skip，不将人工历史称为真实缓存轨迹或模型激活。
- [x] **增量复现与成本控制**：仅运行新增组合、回写/窗口接缝、绑定、公共消费及实际修改影响的定向回归；在已提交干净检出、源码目录外完成 ENV-A 的 Debug/Release 与既有范围内适用 sanitizer 增量，无 skip、告警或非预期报告。不重跑旧全量、量化码点/算术全域证明、已审 RoPE 或旧独立真实权重验收。新增真实组合在合成验证和静态审阅稳定后集中运行，同输入参照供普通/观测及多执行器复用；有问题仅对受影响范围补证。不设性能门槛，不据运行成本推断引擎性能。
- [x] **治理、知识与人工收尾**：实现走本项短命分支，计算/量化提交携带有效 Oracle；完成严格范围审计、差异格式与修改页引用核对。新增契约、组合参照、生产/真实权重及最终知识处置分别保留人工审议。依 D0011 登记唯一契约、选择理由、覆盖与运行入口，回填 knowledge/followups 并同步 STATUS；提交或阶段合入不替代结项。

## 记录

### 范围与依据

- 前置为 [P0038](p0038-attention-projection-closure.md)、[P0039](p0039-attention-output-projection-closure.md)、[P0040](p0040-rope-closure.md)、[P0041](p0041-sparse-attention-closure.md)，均已结项，本项不接收其遗留义务。量化回写复用 [P0014](p0014-act-quant-oracle.md)/[P0017](p0017-act-quant-scalar.md) 与 [P0011](p0011-quant-dequant-scalar.md)；旧规则由 SWA_ATTENTION 链接，不重做组件验收。模型事实只引用 [MODEL](../docs/MODEL.md)，环境为 [BUILD §1](../docs/BUILD.md#1-支持环境) ENV-A。
- 官方阶段与行号、完整组合及接口提案唯一见 SWA_ATTENTION；接口取舍留 [D0034](decisions/d0034-swa-attention-composition.md)。历史由调用方提供并管理，本项只定义单次快照及当前行接入的计算语义，不拥有跨步缓存。
- 范围外：mHC/attn_norm 残差包装、Compressor/Indexer、全局候选/top-k、压缩 KV 与索引 K 的 FP4 动态量化、跨层共享、长期环形缓存所有权/生命周期、持久化与重放、会话调度、多 query/batch/prefill 编排、完整 block/模型、Engram/DSpark/多模态、生产加载器与新 pack 格式、SIMD/CUDA、多卡、融合及性能优化；不承接 P0005、CI 或 bench 工作流。只读镜像、冻结工件及旧已验收语义不变，VERSION 仅随合并流程递增。
- 知识去向：SWA_ATTENTION 承载唯一组合契约，D0034 只记选择理由。参照、生产及真实权重入口的覆盖与运行路由已分别登记 MODEL §4 与 BUILD §7；STATUS 只记状态。契约与知识处置各经人工审议，用户本次通过最终知识审议，knowledge 为 updated，不重复新增契约正文。

### 最终证据

- Python 参照阶段，ENV-A：交付 `ref/swa_attention.py` 普通/trace 共核心及独立期望 `tests/attn/swa_attention_expected.py`。最终仅运行 `tests/attn/test_swa_attention.py` 新增 23/23 用例，无 skip；覆盖小尺寸真实组件链、两头及跨块窗口、十类完成求值的错误接线、联合预检/快照、失败提交和 Python 环境。完整模型尺寸仅为受控接线探针，p=128 为映射证据，不外推完整权重数值验收。全真组件构造及同次透传观测证明 maxBF16 经回写产生 Inf，并由实际 sparse 入口拒绝；与其他受控注入证据分开。
- 在源码外 `/tmp/p0042-reference-szo0128s` 的工作目录执行新增套件；Debug/Release 仅 configure 并核对新 CTest 注册，复用同一 Python 套件结果，不构建 C++、扩大 sanitizer 或重跑旧验收。完整命令、日志及源码前后指纹见 `scratch/p0042-reference/final-1792656258054101668/report.json`，SHA-256 `e2d251ed8cccc4693fbada6f32cbf297d275b4abce944487d088659f5f7ee72a`；源码窗口内指纹一致，报告标记 reference_worktree、dirty=true，属于未提交参照阶段证据，不替代本项后续干净生产验收。
- 参照实现独立审阅无阻塞；测试的零符号恒等假设、受控逆旋转遮蔽及溢出定位问题已修正并经最终新增套件验证。未改旧 oracle、冻结工件或旧数值测试。
- 已提交干净增量，ENV-A：实现 `6d324cf895ffd9616e91c6530ec259f7e223f3af` 经 `git clone --no-local --no-checkout` 独立克隆并 detached 检出至 `/tmp/p0042-clean-g3ywo1en/repo`，三个构建目录均在源码树外。仅构建四个新增目标及库依赖，公共消费、存储/失败、环境及编译选项的 Debug/Release/core ASan+UBSan 分别 5/5、5/5、4/4 通过；三个配置共享一次 Python 驱动，生产参照对照与错误接线 9/9、合成十三张量绑定 13/13 通过。最终选定命令无 skip、告警或 sanitizer 报告；起止 dirty=false，416 个已跟踪文件与提交 blob 一致且指纹不变，十二个唯一执行器身份稳定。完整命令、日志及身份见 `scratch/p0042-clean/formal-1792664307919260112/report.json`，SHA-256 `afde3d9eaca0785815925a6567bfb91fb407dd4b2f9b2661205442254a162766`；重复登记归一前报告及其指纹另保留，登记归一未新增求值。
- 正式固定层真实组合，ENV-A：同一独立干净检出由正式 CLI 消费快照 `2cba9e42` 的层 0 十三原始张量；wo_a 生产转换的 33554432 个 BF16 值全量对照参照通过。人工 input/历史在 p=65 实际组成新路径，一次组合参照供 Debug/Release 普通/观测复用，共 366880 项比较通过。报告 `scratch/p0042-clean/formal-1792664307919260112/formal-swa.json`，SHA-256 `33adc90d7e8cf7ab5f8e4da1e16b290515965268e7d00cc570df37672aa02084`；标记 formal_clean、dirty=false，原始/转换载荷、94 个源文件、20 个模块及两执行器身份窗口稳定。该证据替代此前工作树真实阶段结果，不外推真实模型激活或跨步缓存轨迹。
- 干净验收曾受系统 `/etc/ld.so.preload` 的 `libredirect_ip.so` 干扰，ASan 在进入测试前失败；全树预加载 libasan 又使 Python 退出时报 LSan。最终仅对 sanitizer CTest 和 Python 驱动中指定的 ASan C++ 子进程优先加载 GCC libasan，未关闭检查、修改系统配置或已审源码；两次失败及环境诊断保留于同目录报告/日志，不计通过。临时日志过滤与 CTest 摘要断言修正后仅复用指纹、环境一致的成功命令，不重跑旧测试或已审参照。
- 实现、存储/环境、对照驱动及离线工具的独立审阅无阻塞；最终只读证据核验确认独立克隆、提交 blob、十二个执行器、成功/失败日志、adapter 环境边界及正式载荷身份一致。旧数值语义、既有 oracle 与冻结工件不变。合入前提交范围严格检查 E=0 W=0 I=0，差异格式及修改页引用通过。生产交付已获人工批准；用户本次通过最终知识处置与结项审议，继承上述证据，不以重测或合并动作代替人工批准。

### 评审处置

- 2026-10-22：用户同意范围并要求起草新 P，登记 draft。
- 2026-10-22：用户批准 P0042 并要求按既有文档减负决定推进；转 active，在 p0042-swa-attention-closure 分支形成 SWA_ATTENTION 与 D0034 审议稿，契约审议先于参照编码，P 中契约细节改为单源链接。
- 2026-10-22：用户审核同意契约与决策并要求实现；D0034 转 accepted，进入独立 Python 参照及新增定向验证，参照审议仍先于生产编码。
- 2026-10-22：用户审议同意已交付参照并要求继续；参照关口通过，继承最终 23/23 与源码指纹证据，进入生产 scalar、公共消费及固定层真实权重组合，生产与最终知识处置保留人工审议。
- 2026-10-22：用户审议同意现有改动并要求下一步推进；生产及工作树阶段证据通过人工关口，提交已审实现并推进独立干净增量、正式固定层真实组合与阶段合入，最终知识处置与结项仍保留人工审议。
- 2026-10-22：用户在阶段合入完成、仅余最终人工关口后审议通过当前改动并要求推进；接受既有证据与知识处置，完成结项，同步 completed、knowledge updated 与 STATUS，不重跑测试或改写阶段合入时的授权边界。

### 提交

- `6d324cf`：已审契约、组合参照、生产 scalar、公共消费、固定层绑定与定向验证入库，携带有效 Oracle；VERSION 未变。
- `26836fa`：归档独立干净增量与正式真实组合验收，保留最终人工关口。
- 本次 `--no-ff` 阶段合入将 VERSION 从 0.1.41 递增至 0.1.42；仅同步证据核验与合入簿记，实现保持 `6d324cf` 不变，当时仍为 active、knowledge pending。
- 本次仅提交最终人工批准与结项簿记，不重复合并或递增 VERSION。

## 收尾

- 验收或停止依据：用户本次通过最终审议；继承已审契约、参照、生产及 `6d324cf` 的独立干净三配置增量、正式固定层真实组合与只读证据核验，全部约定交付和人工关口完成。合入后实现未变、报告指纹一致，不重跑测试；不宣称完整 attention 子层/缓存系统、真实模型激活或跨步缓存轨迹、官方 GPU 等价或性能成立。
- 知识处置：updated；唯一组合契约归 [SWA_ATTENTION](../docs/SWA_ATTENTION.md)，参照、生产及真实权重入口的覆盖归 [MODEL §4](../docs/MODEL.md#4-精确性链条)，运行入口归 [BUILD §7](../docs/BUILD.md#7-测试清单)，选择理由归 [D0034](decisions/d0034-swa-attention-composition.md)。本次复用已归档知识，无需新增 docs 正文。
- 剩余义务：无本项遗留或对外移交义务，followups 为空。SWA 环形缓存所有权/生命周期、Compressor/Indexer 与完整 attention 子层组合为独立未立项方向，不作为本项欠账；P0005 等既有范围外工作不变。
