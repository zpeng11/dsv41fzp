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

- **参照（已审）**：33 项及七类完成错误求值。`scratch/p0050-reference/reconciled-reference.json`，SHA-256 `848f8da5f693e0162925abf488b74aec2e96b0923b9841e6217db7dfe8281066`；含原窗、两路审阅与成本指针，dirty=true、非 formal_clean。
- **生产（已审）**：六类实际源码变体、三配置新增六入口及受影响 RoPE 直接回归有效。`scratch/p0050-production/reconciled-production.json`，SHA-256 `5379216ffc3b7698a3a1bdf35c98c2a5066225903fca302d51d3c229da7cab3e`；含有效/失败窗、365 源、27 工件、158 日志及三路审阅。旧变体窗未封存全部前后基线原始输出的已审限定保留，不回填或称单次全过。
- **checkpoint 工作树（已审）**：合成 22 项按 14 补验+7 受影响补验+1 未变断言继承；三配置普通/trace 真实五步共享一次新参照，54,192 元素相符。`scratch/p0050-checkpoint/reconciled-checkpoint.json`，SHA-256 `ba0931da2b09ca251b9caf7a639d84596223916bfa4448358936ca6c86748e9d`；388 源、12 工件、56 日志、真实报告及三路审阅指针齐备。开发修复与运行中改 exec 触发身份拒绝的原窗保留，不改判通过；136 个生产/参照源不变，dirty=true、非 formal_clean。
- **独立干净增量**：实现 `4dfe63c` 通过 no-local 独立克隆 detached 检出 `/tmp/p0050-clean-5b5nbeh2/repo`。559 跟踪文件字节/模式匹配提交、388 受测源匹配已审实现；三配置并发构建，各七入口及编译选项有效覆盖，scalar 16 项和 checkpoint 22 项各一次多执行器共享。21 工件起止稳定，34 命令/68 日志，无 skip、告警或非预期 sanitizer 报告。`scratch/p0050-clean/verified-1793101902312235668/report.json`，SHA-256 `410f8ae6c68eb6621cca96b473d068afbc6e554f901aa3021ef5538422b7be02`；formal_clean、dirty=false。
- **正式真实对照**：复用该干净检出，五步、两个完整组和 pending 尾部；一次新参照（Compressor 五次、双路两次）供三执行器普通/trace 六模式，54,192 元素相符。上述干净目录 `formal-checkpoint.json`，SHA-256 `fff5b228072b486694209ec3212d967f9e5ce2291c08dd8162861e6cdcf03697`；formal_clean、dirty=false，144 源、27 source-only 模块及 14 身份边界稳定，六进程退出 0、stderr 空。
- **方法与成本限定**：只跑新增增量，已审独立参照、实际源码变体与旧全量/真实验收不重跑。核对 CTest 登记 argv/cwd/环境后，直接 C++ 各配置执行、Python 合并多执行器，不称完整 CTest 调度回归；checkpoint 直接链/拒绝主要使用首执行器，多执行器报告覆盖三配置。环境仅封存允许列表；实际样本边界归 MODEL §4，最终人工关口保留。

- **证据审计**：同目录 `audit-summary.json`，SHA-256 `bf8345cffafb3ab5467912be83035d68b439b6910da1309ba8b783acecac4222`；机械审计与 `independent-review.json` 独立只读结论均无阻塞，不复算数值或读取权重。scratch 审计字段误解修正后仅重核旧证据，受测实现未变。

### 评审处置

- 2026-10-27：用户同意双路派生与量化范围并要求起草 P；登记 draft。
- 2026-10-27：用户审议同意 P 范围并要求按既定文档减负原则推进；转 active，起草 COMPRESSED_KV 与 D0042，进入契约审议关口，后续人工关口保留。
- 2026-10-27：用户审议通过契约及 D0042 并要求继续实现；D 转 accepted，建立本项实现分支，进入独立 Python 参照及新增接缝验证，生产及后续人工关口保留。
- 2026-10-27：用户审议通过独立参照、33 项新增验证及覆盖限定并要求继续实现；进入 C++ scalar、公共消费及新增生产验证，生产、真实权重及最终人工关口保留。
- 2026-10-27：用户审议通过生产 scalar、工作树三配置、实际源码变体及证据限定并要求继续实现；进入 layer.2 真实权重绑定与新增贯通验证，独立干净证据、真实权重及最终人工关口保留。

- 2026-10-27：用户审议通过 checkpoint 实现、合成及工作树真实六模式证据与限定并要求继续；提交已审实现，进入独立干净三配置新增增量与 formal 真实对照，知识充分性、最终人工验收及合入关口保留。

### 提交

- `4dfe63c`：已审契约、参照、生产与 layer.2 五张量绑定及新增验证，携带有效 Oracle；VERSION 保持 0.1.49，为独立干净复现的受测提交。

## 收尾

- 验收或停止依据：active；契约、独立参照、生产及 checkpoint 工作树证据与限定已获用户审议；4dfe63c 的独立干净三配置新增增量及 formal_clean 真实六模式对照已交付，等待最终人工验收、知识充分性及合入批准。
- 知识处置：pending；契约归 COMPRESSED_KV、理由归 D0042，实际覆盖与运行入口已更新 MODEL §4、BUILD §7，知识充分性保留最终评审。
- 剩余义务：未接收前项遗留；独立干净与正式真实证据已交付，仍保留最终人工审议及合入，范围外消费者不记为欠账，终态时核定 followups。
