---
id: P0050
title: 建立 ratio-2 压缩 latent 到主 KV 与索引 K 的双路参照、生产 scalar 及 layer.2 真实闭环
status: active
created: 2026-10-27
updated: 2026-10-27
knowledge: pending
docs: [docs/COMPRESSED_KV.md, docs/COMPRESSOR.md, docs/FP4_ACTQUANT.md, docs/ROPE.md, docs/ATTENTION_PROJECTION.md, docs/MHC.md, docs/QUANT.md, docs/MODEL.md, docs/BUILD.md]
bench: []
decisions: [D0011, D0032, D0039, D0040, D0041, D0042]
followups: []
---

## 意图

接续已结项的 P0048、P0049，将同一个未旋转 BF16 latent 派生为可供缓存消费的主 KV 与索引 K 两路压缩行，而非继续增加固定层包装。在同一 P 内完成组合契约、独立 Python 参照、生产 C++ scalar 与 layer.2 真实权重贯通；交付两路 packed 数据、scale 及明确的组位置归属，不以行产物成立推定持久缓存、Indexer 检索、CSA2 或整层成立。

## 验收

- [x] **契约审议**：[COMPRESSED_KV §1～§4](../docs/COMPRESSED_KV.md) 与 [D0042](decisions/d0042-compressed-kv-composition.md) 已获用户审议通过，进入独立参照阶段；继承前置验收，不由 CPU 契约推定官方 GPU 位等价。
- [x] **独立参照与期望**：契约 §3 的共核心参照、独立接缝期望及 33 项新增验证已交付，既有 BF16 重建组合核对通过，证据见下、覆盖限定归 MODEL §4；用户本次审议通过参照与覆盖限定，进入生产阶段。仅复用必要单向量 RoPE 私有接缝，未复制旧算术、修改旧 oracle 或聚合组件内部 trace。
- [x] **新增接缝与错误检出**：覆盖零与零符号、阶段舍入、多个压缩组、非零组首及位置边界；针对旋转位置/槽号混用、先旋转再投影、profile 串线及分组/打包错误，适用变体须在正确基线下完成错误求值并产生数值、阶段位或位置归属差异。拒绝、崩溃和执行器故障不算数值检出，随机仅作补充；不重证旧组件内部边界。
- [x] **数值域与整体失败**：验证契约 §2、§4 的外部拒绝与中间运行失败、两路整体交付、输入不变及正式/观测尾部保护；不改写旧组件域，不以人工输入推定真实激活上界。
- [x] **生产与联合边界**：契约 §4 的完整模型形状 scalar、公共消费及同核心观测已交付，工作树三配置新增验证、六类实际源码变体及受影响 RoPE 直接回归通过，证据见下、覆盖限定归 MODEL §4；用户本次审议通过生产、证据及限定，进入真实权重绑定阶段。
- [x] **layer.2 真实贯通**：依契约 §5 完成同快照权重绑定与正式 Compressor 状态/latent 实际贯通，覆盖多个完整组及 pending 尾部；逐字段核对身份、位置、两路产物与必要接缝，缺材料或故障非零退出、不 skip、不拼接旧报告。用户本次审议通过实现、工作树真实证据及覆盖限定，正式干净证据留后续验收。
- [ ] **增量复现与成本控制**：ENV-A 源码外 Debug/Release/core ASan+UBSan 的本项新增入口及编译选项通过，无 skip、告警或非预期 sanitizer 报告；独立干净检出及正式真实证据须 formal_clean、dirty=false、运行窗口身份稳定。只运行新增验证及实际改动影响的直接回归，不重跑旧全量、旧长验证或同阶段已封存证明；配置尽可能并行，新真实组合在合成与静态审阅稳定后集中运行，一次新同输入参照供普通/trace 和多执行器复用。
- [ ] **治理、知识与人工收尾**：实现走本项短命分支，提交携带有效 Oracle，合入前严格仓库检查；保留各阶段及最终人工审议关口。按 D0011 归档并登记实际覆盖/运行入口；最终验收及合入获准后按 --no-ff 合入，VERSION 仅随合并递增 patch，同提交同步 P/STATUS、knowledge 与 followups，不以测试通过或合入替代人工验收。

## 记录

### 范围与依据

- 前置 [P0048](p0048-fp4-kv-index-quant-closure.md)、[P0049](p0049-compressor-closure.md) 已结项，无移交；遵守 D0039 的非逐层包装边界。环境限 [BUILD §1](../docs/BUILD.md#1-支持环境) ENV-A。
- 契约及来源唯一归 [COMPRESSED_KV](../docs/COMPRESSED_KV.md)，取舍归 [D0042](decisions/d0042-compressed-kv-composition.md)；D0011 路由：覆盖归 MODEL §4，运行归 BUILD §7，P/STATUS 只留过程、验收与指针。
- 不做 Indexer Q/weights_proj、打分/ReLU/top-k/候选池、跨层索引共享、持久 cache/会话、完整 CSA2/Attention/整层/多层、ratio=1/batch/prefill、生产加载器/pack、GPU/SIMD/多卡及性能。P0005/CI/bench、只读镜像及冻结工件不变，不声明 minor 里程碑。

### 最终证据

- **参照（已审）**：33/33、七类完成错误求值；正常两配置核同 argv 后只跑一次，两个 sanitizer scope 不注册。`scratch/p0050-reference/verified-1793096561181724780/report.json`，SHA-256 `5433c3240a1e20f8a9272d14916d7c9077154b1a86499a90509c12cc6dcbe21b`；356 源文件、19 命令/38 日志稳定，dirty=true，非 formal_clean。两路只读审阅归同目录 `review-summary.json`；未跑旧套件或真实权重。
- **生产（已审）**：Debug/Release/core ASan+UBSan 各六入口、Python 16 项共享上级期望、六类实际源码变体及受影响 RoPE 消费/合同/环境与 24 个正逆代表对照有效。综合 `scratch/p0050-production/reconciled-production.json`，SHA-256 `5379216ffc3b7698a3a1bdf35c98c2a5066225903fca302d51d3c229da7cab3e`；含主/定向补窗、365 源文件、27 工件、158 日志及三路审阅指针。开发修复及恒等夹具改非对称材料后仅按影响补验；原失败/停止窗保留。旧变体窗未封存全部前后基线原始输出的已审限定保留，不回填或冒称单次全过。
- **checkpoint 工作树（已审）**：新增合成 22 项按有效窗拼接：14 项定向补验、7 项受影响用例补验、1 项未变纯断言继承。三配置并行增量构建、注册及编译选项通过；直接链/拒绝主要使用首执行器，多执行器报告实际比较三配置。新 exec 早期头校验、测试解析/普通返回类型和负控已修；helper fresh/source-only 与实际 binding 身份闭合，三路只读审阅无剩余已识别阻塞，归 `scratch/p0050-checkpoint/review-summary.json`。
- **真实组合**：同快照五张量总载荷 10,618,112 字节；五步、两个完成组及 pending 尾部，组首/槽为 0/0、2/1。一次新参照（Compressor 五次、双路两次）供三配置普通/trace 六模式复用，54,192 元素相符。`scratch/p0050-checkpoint/real-worktree-1793100918094772826/report.json`，SHA-256 `05e6fa3e7bd46e109e1be164512f70588c508e856daffd953b5e732805fecfb4`；窗口源码/模块/载荷/执行器稳定，dirty=true、stage_worktree_nonformal，不拼旧数值报告。
- **综合与成本限定**：`scratch/p0050-checkpoint/reconciled-checkpoint.json`，SHA-256 `ba0931da2b09ca251b9caf7a639d84596223916bfa4448358936ca6c86748e9d`；388 源文件、12 工件、56 命令日志及原编译失败/身份漂移窗保留。运行中改 exec 触发身份拒绝的原窗不改判通过；冻结后才补验。136 个生产/参照源文件指纹继承不变，未复跑旧全量、已审参照/生产或旧真实验收；环境仅封存允许列表，不声称完整环境归档。入口按登记 argv 直跑，不称完整 CTest 调度回归；最终严格检查 E=0/W=0/I=0、六页 385 条本地引用/锚点及格式通过。非 formal_clean，后续人工与独立干净关口保留。

### 评审处置

- 2026-10-27：用户同意双路派生与量化范围并要求起草 P；登记 draft。
- 2026-10-27：用户审议同意 P 范围并要求按既定文档减负原则推进；转 active，起草 COMPRESSED_KV 与 D0042，进入契约审议关口，后续人工关口保留。
- 2026-10-27：用户审议通过契约及 D0042 并要求继续实现；D 转 accepted，建立本项实现分支，进入独立 Python 参照及新增接缝验证，生产及后续人工关口保留。
- 2026-10-27：用户审议通过独立参照、33 项新增验证及覆盖限定并要求继续实现；进入 C++ scalar、公共消费及新增生产验证，生产、真实权重及最终人工关口保留。
- 2026-10-27：用户审议通过生产 scalar、工作树三配置、实际源码变体及证据限定并要求继续实现；进入 layer.2 真实权重绑定与新增贯通验证，独立干净证据、真实权重及最终人工关口保留。

- 2026-10-27：用户审议通过 checkpoint 实现、合成及工作树真实六模式证据与限定并要求继续；提交已审实现，进入独立干净三配置新增增量与 formal 真实对照，知识充分性、最终人工验收及合入关口保留。

### 提交

- 本次实现提交：已审契约、参照、生产与 layer.2 五张量绑定及新增验证，携带有效 Oracle；VERSION 保持 0.1.49，供独立干净复现。

## 收尾

- 验收或停止依据：active；契约、独立参照、生产及 checkpoint 工作树证据与限定已获用户审议；本次进入已审实现提交、独立干净三配置增量与正式真实对照，最终人工验收及合入关口保留。
- 知识处置：pending；契约归 COMPRESSED_KV、理由归 D0042，实际覆盖与运行入口已更新 MODEL §4、BUILD §7，知识充分性保留最终评审。
- 剩余义务：未接收前项遗留；本项仍有独立干净增量、正式真实证据与最终人工关口，范围外消费者不记为欠账，终态时核定 followups。
