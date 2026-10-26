---
id: P0047
title: 建立显式材料上的 layer.0→layer.1 单 token 连续前向参照、生产 scalar 与双层真实权重闭环
status: completed
created: 2026-10-26
updated: 2026-10-27
knowledge: updated
docs: [docs/TWO_LAYER_FORWARD.md, docs/SWA_BLOCK.md, docs/LAYER1_BLOCK.md, docs/ENGRAM.md, docs/MHC.md, docs/MODEL.md, docs/BUILD.md]
bench: []
decisions: [D0011, D0036, D0038, D0039]
followups: []
---

## 意图

接续 P0044、P0046，建立显式材料上的首个双层连续前向闭环，不以两层分别通过代替跨层残差/pre、失败交付及真实权重组合成立。固定双层、单 token、文本、无状态，不扩成任意层框架或推理引擎。

## 验收

- [x] **前置与契约审议**：继承 P0044、P0046 及上游证据，不重复前置长验收。[TWO_LAYER_FORWARD](../docs/TWO_LAYER_FORWARD.md) 与 [D0039](decisions/d0039-two-layer-forward-composition.md) 已获用户批准，按 D0011 精简后进入独立参照。
- [x] **独立参照与错误检出**：契约 §2 的共核心参照及新增 26 项验证已交付，独立期望与限定见下及 MODEL §4；用户本次审议同意参照、证据与覆盖限定，进入生产编码。
- [x] **生产与联合边界**：契约 §3 的 scalar、公共消费者及观测已交付；联合预检、存储/失败/资源/环境与直接参照对照的工作树增量通过，证据及限定见下。用户本次审议同意生产实现、证据与覆盖限定，进入提交后干净验证。
- [x] **双层真实权重**：契约 §4 的同快照连续组合已完成，四个正式结果及接缝对一次新参照按位比较通过；用户本次最终审议接受正式证据和覆盖限定。
- [x] **增量与成本控制**：已提交的独立干净检出、源码外三配置新增增量及集中一次正式真实组合通过，无 skip、告警或非预期 sanitizer 报告；身份、成本及环境取证限定见最终证据，用户本次最终审议接受，不称全程零冗余。
- [x] **治理与人工收尾**：本项分支、有效 Oracle 提交、--no-ff 合入与 VERSION 纪律成立，仓库/格式/引用检查通过；用户本次最终批准正式证据、覆盖限定及知识处置，回填 knowledge updated、followups 并同步 STATUS，据此结项，不以合入替代验收。

## 记录

### 范围与依据

- 前置为已结项的 [P0044](p0044-swa-block-closure.md)、[P0046](p0046-layer1-block-closure.md)，Engram 经后者继承 [P0045](p0045-engram-consumption-closure.md)；无遗留移交。新增规则唯一归 TWO_LAYER_FORWARD，取舍归 D0039，既有组件只链接；官方来源、模型与环境见契约。
- 范围外：layer.2/更高层及 Compressor/Indexer/CSA2/相关 FP4 动态量化/共享 KV/CED；tokenizer/hash/行选择与整表缓存预取；embedding/head、完整模型/生成循环、跨步缓存、多 token/batch/prefill、多模态/DSpark；通用层框架、生产加载器/pack、SIMD/CUDA/多卡、融合与性能优化。不改 P0005、CI、bench 工作流、只读镜像、冻结工件，不声明 minor 里程碑，也不建立逐层增加固定包装路线。
- [D0011](decisions/d0011-doc-single-source.md) 路由：契约/D 不重复记录证据；MODEL §4、BUILD §7 仅登记实际交付的覆盖/运行入口，P/STATUS 记状态和最终证据，临时材料进 scratch。契约批准不等于参照、生产或正式真实验收。

### 最终证据

- 独立参照，ENV-A：稳定窗口新增 26/26，无 skip；116 源文件起止身份一致，既有 oracle/测试未改。注册核对正常 Debug/Release 同一入口，core/quant sanitizer 均不注册；驱动 error/skip/无匹配退出 1/1/2。综合 `scratch/p0047-reference/reconciled-1792986333836695544.json`，SHA-256 `a817428a9ce567eadce9f59d56fa57377961f9857f8724e4dd04fca06818ef7b`，含命令/原始日志与逐文件身份指针；dirty=true、非 formal_clean。
- 独立期望复用上游测试期望，不调用被测双层核心造真值；接线错误完成求值并被检出。实际覆盖及限定唯一见 MODEL §4，运行登记见 BUILD §7。前测类型检查缺口及审阅发现的六个 HC 可变夹具脱离均已修补；后者未改参照，最终完整新增套件已重跑通过，独立复核无剩余问题。开发预跑与被取代报告留 scratch，不称全程零重复。用户本次审议接受参照证据与覆盖限定。
- 生产工作树，ENV-A：源码外三配置新增公共消费/合同/环境/认证/编译选项各 5/5，scalar 12/12、双层绑定合成 22/22，无 skip、告警或非预期 sanitizer 报告；参数检查提取触达的 Engram/SWA 子层/layer.1 合同仅在 Release、core ASan 各 3/3 定向回归。核心/标量与工具分别封窗，374/396 源文件、15/3 执行器各自起止稳定、重叠身份一致；直接 CLI help 成功、真实 formal dirty 门禁拒绝成立。综合 `scratch/p0047-production/reconciled-1792998970628416103.json`，SHA-256 `c0b97843434470833260138046c71fd7f96afac2425fd1fd6e2cc54ab9b9523d`，含原始日志及开发记录；dirty=true、非 formal_clean，不代替真实快照验收。
- 评审发现的容量、负控/夹具、工具身份/分层绑定/协议及有界读取问题均已修并定向复核，未改旧 oracle/算术。一次筛选脚本在测试前重复匹配编译检查别名而失败；收紧筛选后仅复用身份未变的六条成功构建命令，全部新增测试另窗完成。开发预跑、身份漂移和被取代报告如实留 scratch，不称全程零冗余；独立只读证据审计核对 396 源文件、18 执行器、86 日志及全部引用通过，未重算数值。覆盖限定唯一归 MODEL §4；用户本次接受生产及工作树证据，最终正式关口保留。

- 独立干净增量，ENV-A：`92be46a` 经 `git clone --no-local --no-checkout` detached 到 `/tmp/p0047-clean-toyhqpcs/repo`，源码外 Debug/Release/core ASan+UBSan 各 5/5，scalar 12/12、绑定合成 22/22，无 skip、告警或非预期报告。508 跟踪文件逐字节匹配提交，12 执行器起止稳定，31 命令/62 日志核对通过。报告 `scratch/p0047-clean/clean-1793000664076480807/report.json`，SHA-256 `dfff346cea686c6d1d4b8cb40d92c00d472f4d9886636e069be215eee0b4bfc7`；仅新增范围，不重跑已审参照或旧长回归。
- 正式真实组合，ENV-A：同一干净提交绑定快照 `2cba9e42` 的双层文本路径 4672 张量，两层完整专家表及 24 有序行/同行 scale；各 wo_a 转换 33554432 BF16 完整对照通过。人工残差/非默认 pre/不同历史在 p=65 连续贯穿，一次新参照供 Debug/Release 普通/trace 复用，170016 项比较一致。报告同目录 `formal-two-layer-1793007291744608000.json`，SHA-256 `80eba24f45d23581d88e641fd28ace8b9f0f78e960a1bab39bd6163c27661103`；formal_clean、dirty=false，135 源文件/39 模块/两执行器身份稳定。
- 干净与正式综合同目录 `reconciled-two-layer-1793025531547090394.json`，SHA-256 `15843ea4a7ee4a7786146d4b80772f04d22e71adc9b6f58329739e0c1b4060ec`；独立只读审计无阻塞，未重算数值。逐命令有效环境未封存，预载隔离由驱动源码及子进程测试支持，不冒称历史快照；HC storage 的内部层名和 history 配方摘要展示限定归 `scratch/p0047-clean/final-audit.json`。真实样本边界见 MODEL §4；输入快照仅按只读打开/映射使用，不宣称只读挂载。用户本次最终审议接受证据、限定及知识处置。

### 评审处置

- 2026-10-26：用户同意范围并授权起草，登记 draft；随后审议通过 P，转 active，建立 `p0047-two-layer-forward-closure` 分支及契约/D 草案。
- 2026-10-26：用户同意契约范围和内容，要求按文档减负原则推进；D0039 转 accepted，依 D0011 精简重复正文，进入独立参照，保留后续人工关口。
- 2026-10-26：用户审议同意独立参照、26 项新增验证与覆盖限定并要求推进实现；进入生产 scalar、联合权重工具及工作树增量阶段，生产和正式验收关口保留。
- 2026-10-26：用户审议同意生产实现、工作树增量与覆盖限定并要求继续；提交已审实现，推进独立干净复现和正式双层真实权重，完成后按既定流程阶段合入，最终人工收尾保留。
- 2026-10-27：用户最终审议通过正式证据、覆盖限定及知识处置并要求结项；同步 STATUS，不重复数值验证、合并或递增 VERSION。

### 提交

- `92be46a`：已审契约、参照、生产、双层联合工具及验证，携带有效 Oracle；VERSION 保持 0.1.46。
- `58e5618`：归档干净增量与正式真实证据，保留最终人工关口。
- `1bf1a58`：`--no-ff` 阶段合入 main，VERSION 由 0.1.46 递增至 0.1.47；受测实现不变，当时 status active、knowledge pending，最终人工收尾保留。
- 本次仅提交最终人工批准与结项簿记，不重复合并或递增 VERSION。

## 收尾

- 验收或停止依据：用户本次最终审议通过；继承已审契约、参照、生产与 `92be46a` 的独立干净三配置增量、正式双层真实组合及只读核验，全部约定交付和人工关口完成。阶段合入后实现未变，不重跑数值验证；覆盖限定见 MODEL §4，不宣称 token 驱动推理、真实激活/连续缓存、其他层/完整模型、GPU 或性能成立。
- 知识处置：updated；唯一组合契约归 [TWO_LAYER_FORWARD](../docs/TWO_LAYER_FORWARD.md)，选择理由归 [D0039](decisions/d0039-two-layer-forward-composition.md)，实际覆盖归 [MODEL §4](../docs/MODEL.md#4-精确性链条)，运行入口归 [BUILD §7](../docs/BUILD.md#7-测试清单)。用户本次接受既有归档及知识处置，无需新增重复正文。
- 剩余义务：无本项遗留或对外移交义务，followups 为空。token/hash、缓存、压缩索引、其他层及优化等为独立未立项方向，不作为本项欠账；P0005 等范围外工作不变。
