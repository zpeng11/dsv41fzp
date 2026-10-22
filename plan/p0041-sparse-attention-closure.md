---
id: P0041
title: 建立单 query 无状态稀疏注意力计算核的参照与生产 scalar 闭环
status: completed
created: 2026-10-22
updated: 2026-10-22
knowledge: updated
docs: [docs/SPARSE_ATTENTION.md, docs/MODEL.md, docs/BUILD.md, docs/ATTENTION_PROJECTION.md, docs/ROPE.md, docs/QUANT.md, docs/MHC.md, docs/ROUTER.md]
bench: []
decisions: [D0011, D0032, D0033]
followups: []
---

## 意图

接续已结项的 P0038/P0039/P0040，补齐前后投影与正逆 RoPE 之间的无状态注意力计算中段：消费已旋转 Q、调用方给定的共享 KV 逻辑值与已选索引，完成索引读取、QK 打分、分块在线 softmax、attn_sink 与值聚合，交付逆 RoPE 前的 BF16 输出。同一 P 完成数值契约、独立 Python 参照、生产 scalar 与轻量固定层 sink 权重验证，不止于通用 softmax helper，不以此宣称完整 attention 或 K-A2 已完成。

## 验收

- [x] **前置与契约审议**：继承所需组件的已通过证据，不重跑前置验收。[SPARSE_ATTENTION §1～§4](../docs/SPARSE_ATTENTION.md#1-输入边界与索引) 定义完整模型边界、稀疏读取、逐阶段数值/认证、空选择、观测及存储/环境保证；契约与 [D0033](decisions/d0033-sparse-attention-numerics.md) 经用户审议后编码，不以范围批准代替数值契约批准。
- [x] **独立计算参照**：交付单 query 完整计算核的普通/trace 参照，按实际索引消费同一份共享 KV 作为 K 与 V。以独立精确算术、区间认证及布局期望验证新增打分、在线状态更新、sink、BF16 权重转换与值聚合；不以被测 helper 或一次高精度 softmax 加矩阵乘作为同契约真值。参照和边界证据经用户审议后再实现生产。
- [x] **生产入口与同核心观测**：在 `src/attn` 与对应公共头交付固定完整模型 heads/head_dim 的生产 scalar、最小构建接线及公共消费者；候选容量遵循 MODEL 的模型边界。普通/观测共核心，直接对照上一级参照，记录同次实际打分、在线状态、权重落点与聚合等约定边界，不重算上游轨迹。小尺寸私有探针不代替完整模型形状和公共消费能力。
- [x] **数值、索引与接线检出**：覆盖纯 SWA 与 SWA 加全局候选的给定布局、非平凡多块归约、尾块、无效槽、全部 heads/channels 及约定的数值边界。错索引/顺序、漏 mask、错误跨块重缩放、遗漏 sink 或让其贡献 value、遗漏/移动 BF16 权重落点、误用独立 V 或跨 head 串线等错误，须在同例正确基线下完成错误求值并产生阶段或输出差异；拒绝、协议与执行器故障不计为数值检出。
- [x] **存储、失败与环境**：按已审契约验证索引越界与非法负值、尺寸/容量/字节计数、借用载荷稳定性、别名、只读输入及尾部保护、工作区资源和正式结果/观测的提交语义；无效槽不得读取 KV。分别覆盖外部拒绝、中间数值域失败和适用的认证失败。新增普通/观测成功及失败路径核对完整 MXCSR 与适用的舍入/下溢保证，不从旧算术组件外推。
- [x] **固定层 sink 真实权重验证**：轻量绑定 `layers.0.attn.attn_sink`，独立核对名称、FP32 dtype、shape、限界读取字节与载荷指纹；与可复现人工 Q/KV/索引组合，比较完整模型输出及约定阶段。保留快照、源码/执行器、输入与权重身份及退出状态、stdout/stderr；缺权重或执行器故障非零退出、不 skip。不加载或重复验收整套前后投影权重，不将人工输入称为真实模型激活。
- [x] **增量复现与成本控制**：只运行新增参照、生产、绑定、公共消费及实际修改影响的定向回归；在已提交干净检出、源码目录外完成 ENV-A 的 Debug/Release 与适用 sanitizer 增量，无 skip、告警或非预期报告。不重跑旧全量、旧算术全域证明、P0038/P0039 真实投影或 P0040 频率/旋转验收，不对历史配置作无差别组合。完整形状采用代表性输入，定向边界补足错误检出；稳定后集中运行真实 sink 验证，同输入参照结果可供多个执行器复用。不设性能门槛，不据运行成本推断引擎性能。
- [x] **治理、知识与人工收尾**：实现走本项短命分支，计算提交携带有效 `Oracle:`；完成严格范围审计、差异格式与修改页引用核对。契约、参照、生产/真实权重及最终知识处置分别人工审议；依 D0011 登记唯一契约、决策理由、验证覆盖与运行入口，回填 knowledge/followups 并同步 STATUS。阶段合入不替代结项。

## 记录

### 范围与依据

- 前置为 [P0038](p0038-attention-projection-closure.md)、[P0039](p0039-attention-output-projection-closure.md)、[P0040](p0040-rope-closure.md)，均已结项，本项不接收其遗留义务。边界见 [ATTENTION_PROJECTION](../docs/ATTENTION_PROJECTION.md) 与 [ROPE](../docs/ROPE.md)；模型形状、共享 KV、候选布局及 sink 事实只引用 [MODEL §1、§2.4～§2.5、§3.3](../docs/MODEL.md#1-概览)，环境引用 [BUILD §1](../docs/BUILD.md#1-支持环境) ENV-A。
- 官方阶段与来源、输入截断边界只见 [SPARSE_ATTENTION §1～§2](../docs/SPARSE_ATTENTION.md#1-输入边界与索引)。取舍理由归已接受的 D0033；契约已获用户审议，不由源码推定 GPU 逐位等价。只复用所需既有算术，不因实现便利改写旧 oracle 或扩成通用框架。
- 范围外：动态 KV 量化与打包、内联双格式反量化、SWA 环形缓存与生命周期、索引生成/top-k、Compressor/Indexer、跨层共享、正逆 RoPE 执行与前后投影组合、mHC/attn_norm 包装、完整 attention/block/模型、生产加载器与解码循环、多 query/batch/prefill 编排、Engram/DSpark/视觉、SIMD/CUDA、多卡、融合及性能优化；不承接 P0005、CI 或 bench 工作流。只读镜像、冻结工件与旧已验收语义不变，VERSION 仅随合并流程递增。
- 知识去向：SPARSE_ATTENTION 为唯一数值与接口契约，D0033 只记选择理由，既有算术规则仅链接。MODEL §4 已分别登记参照、生产和 sink 绑定的覆盖，BUILD §7 已登记实际运行入口；STATUS 仅记状态。用户本次通过最终知识审议，knowledge 为 updated，不重复新增契约正文。

### 最终证据

- Python 参照阶段，ENV-A：`ref/sparse_attention.py` 与 `_sparse_attention_math.py` 已交付，普通/trace 共核心；固定常量、正负指数以独立精确格点和对数中点区间核对，新增分块接线、完整模型形状、稀疏读取、失败域及 MXCSR/Decimal 保持均有定向证据。最终仅运行 `tests/attn/test_sparse_attention_math.py` 14/14 与 `tests/attn/test_sparse_attention.py` 18/18，共 32/32，无 skip；无匹配负控按预期退出 2。四个临时源码突变在正确基线通过后完成错误求值并产生阶段差异，覆盖错索引、遗漏分子重缩放、误用 FP32 值权重与 sink 贡献分子；其他错误接线期望另作夹具区分证据。
- 已审参照命令、完整日志及源码前后指纹见 `scratch/p0041-reference/final-1792604646132486667/report.json`；源码外执行、身份一致，属于未提交参照阶段证据。跨作者只读审阅无阻塞，后续生产继承该证据，不重跑参照套件。
- 已提交干净增量，ENV-A：实现 `586b2748248f3317bbb06b59ee359045857ac3c6` 经 `git clone --no-local --no-checkout` 独立克隆并 detached 检出至 `/tmp/p0041-clean-0qai557n/repo`，三个构建目录均在该源码树外；只构建四个新增执行目标及库依赖，Debug/Release/core ASan+UBSan 各 8/8 新增 CTest 通过，三配置编译选项检查通过，无告警、skip 或 sanitizer 报告。起止 dirty=false、398 个已跟踪文件指纹一致。命令、完整日志、源码与十二个执行器身份见 `scratch/p0041-clean/report.json` 及同目录日志，报告 SHA-256 `2d9b8333850a8953cd3059e918570963f6407a03cb877a7fa7a9180374f6208c`。主核与数学独立审阅无阻塞，验收工具七项问题已修正并复核关闭；最终干净结果接续已审工作树证据。独立只读证据核验无阻塞，确认克隆无共享对象/alternates、提交 blob 与文件指纹一致，十二个执行器及正式 sink 的源码/载荷身份均吻合。
- 正式真实 sink，ENV-A：同一独立干净检出以正式 CLI 消费固定快照 `2cba9e42` 的 `layers.0.attn.attn_sink`，人工 Q/KV/索引进入 Debug/Release 两执行器；普通/trace 与全部阶段共 264832 项比较通过。报告为 `scratch/p0041-clean/formal-sink.json`，标记 `formal_clean`、dirty=false，源码/执行器、绑定元数据及完整载荷身份窗口稳定；SHA-256 `a0c41382be810062ea12f80f0d4c93dcdb6fcd7576515f4625032b2b2650ed64`。此证据替代本项此前 dirty 阶段结果，不外推真实模型激活。
- 本次不重跑旧测试、已审参照或旧真实验收；既有 oracle、冻结工件不变。实现提交与阶段合入范围严格检查 E=0 W=0 I=0；用户本次通过最终知识处置与结项审议，继承上述证据，不以重测或合并动作代替人工批准。

### 评审处置

- 2026-10-22：用户同意单 query 无状态稀疏注意力计算核范围并要求起草新 P；登记 draft，保留草案及后续契约、参照、生产与最终知识处置的人工审议。
- 2026-10-22：用户批准 P0041 并要求按 D0011 文档减负精神推进；转 active，在 `p0041-sparse-attention-closure` 分支形成 SPARSE_ATTENTION 与 D0033 待审稿，P 中重复契约改为链接，契约审议先于参照编码。
- 2026-10-22：用户审核同意契约并要求实现；契约关口通过，D0033 转 accepted，进入独立 Python 参照与新增定向验证，参照审议仍先于生产编码。
- 2026-10-22：用户审议通过已交付参照并要求继续；参照关口通过，继承最终 32/32 与只读审阅证据，进入生产 scalar、公共消费及固定层 sink 绑定，生产与最终知识处置保留人工审议。
- 2026-10-22：用户审议通过生产交付并要求继续；生产关口通过，提交已审实现并推进独立干净检出增量、正式 sink 验收与阶段合入，最终知识处置与结项保留人工审议。
- 2026-10-22：用户要求继续完成推进；依据已归档干净证据与既定授权完成阶段合入，未将继续推进解释为最终知识处置或结项批准。
- 2026-10-22：用户在已说明阶段合入完成、仅余最终人工关口后审议同意并要求继续；接受既有证据与知识处置，完成结项，同步 completed、knowledge updated 与 STATUS，不重跑测试或改写阶段合入时的授权边界。

### 提交

- `586b274`：已审契约、参照、生产 scalar、公共消费、sink 绑定与定向验证入库，携带有效 Oracle；VERSION 未变。
- `e2c2169`：归档正式独立干净增量与 sink 验收，保留最终人工关口。
- `d41ec7c`：`--no-ff` 阶段合入，合并流程将 VERSION 从 0.1.40 递增至 0.1.41；当时保留 active、knowledge pending，未据合入结项。
- 本次仅提交最终人工批准与结项簿记，不重复合并或递增 VERSION。

## 收尾

- 验收或停止依据：用户本次通过最终审议；继承已审参照、生产及 `586b274` 的独立干净三配置增量、正式 sink 验收与证据核验，全部约定交付和人工关口完成。合入后实现未变、报告指纹一致，不重跑测试；不宣称完整 K-A2/attention/block、真实模型激活、官方 GPU 等价或性能成立。
- 知识处置：updated；唯一数值与接口契约及认证依据归 [SPARSE_ATTENTION](../docs/SPARSE_ATTENTION.md)，模型事实与验证覆盖归 [MODEL](../docs/MODEL.md)，运行入口归 [BUILD §7](../docs/BUILD.md#7-测试清单)，选择理由归 [D0033](decisions/d0033-sparse-attention-numerics.md)。本次复用已归档知识，无需新增 docs 正文。
- 剩余义务：无本项遗留或对外移交义务，followups 为空。KV 动态量化/cache、Compressor/Indexer 与完整 attention 组合为独立未立项方向，不作为本项欠账；P0005 等既有范围外工作不变。
