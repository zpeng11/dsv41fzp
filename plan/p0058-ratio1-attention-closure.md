---
id: P0058
title: 建立 ratio-1 Full 主注意力单步组合参照、生产 scalar 与 layer.20 真实权重闭环
status: completed
created: 2026-10-31
updated: 2026-10-31
knowledge: updated
docs: [docs/RATIO1_ATTENTION.md, docs/RATIO1_KV.md, docs/CANDIDATE_INDEXER.md, docs/COMPRESSED_ATTENTION.md, docs/SPARSE_ATTENTION.md, docs/SWA_ATTENTION.md, docs/ATTENTION_PROJECTION.md, docs/ROPE.md, docs/QUANT.md, docs/MODEL.md, docs/BUILD.md]
bench: []
decisions: [D0011, D0039, D0044, D0047, D0049, D0050]
followups: []
---

## 意图

接续已结项的 P0055、P0057，让 ratio-1 Full 检索选出的主 KV 行实际参与主注意力并影响输出，而非停留于行生产和索引检索。在显式 SWA 与同源双路历史快照上，建立从已完成 attn_norm 的当前 token 输入到完整输出投影结果的单步组合；同一 P 交付独立 Python 参照、生产 C++ scalar 与 layer.20 真实权重贯通，并正式交付本次选择及候选池。成功不推定跨步运行时、完整 Block 或完整模型成立。

## 验收

- [x] **组合契约与决策审议**：[RATIO1_ATTENTION §1～§5](../docs/RATIO1_ATTENTION.md) 与 [D0050](decisions/d0050-ratio1-attention-composition.md) 已获用户审议通过，进入独立参照与新增验证阶段；显式历史、同源接线、正式结果及整体失败边界只归契约，保持旧 oracle、公开语义、格式与认证预算不变。
- [x] **独立参照与同源接线**：契约 §3 的普通/trace 共核心参照、独立期望及37方法新增验证已交付，用户审议通过参照、证据与覆盖限制，进入生产阶段；实际覆盖只归 MODEL §4，生产只对照验证链上一级，不以生产副本或旧报告拼接充当独立期望。
- [x] **候选映射与错误检出**：已审参照接缝模拟、三配置上级对照与三类实际生产源码变体完成首位置/奇偶、窗口、当前行可见、超过选择上限的消费及正式选择/池发布验证；主 KV 错误消费实际改变 hidden，qr 串线另改变 selected，池变体改变正式 blocks。用户接受具体覆盖及限制，唯一归 MODEL §4；拒绝、崩溃和执行器故障未计作数值检出，不重复证明旧检索器内部规则。
- [x] **生产 scalar 与整体交付**：契约 §4 的 df_attn scalar、公共消费及最小同核心观测已交付；用户审议通过三配置新增原生验证、27方法共享上级对照、三类实际源码变体、必要直接回归及覆盖限制，进入真实权重阶段。联合预检、四类正式产物成功后统一交付、资源/环境及错误检出的实际覆盖只归 MODEL §4。
- [x] **layer.20 真实贯通**：同一 checkpoint 快照按名、形状/dtype、字节与有界区间绑定本项所需权重。测试侧每步由 P0057 正式双路产物追加全局历史，进入本项真实主注意力消费，成功后用正式 current_kv 续接局部窗口，并比较 hidden、选择/池及必要接缝；不手造行/池、不从 trace 或工作区代替正式上游产物，不用重复检索补齐发布。少量可复现人工输入不称真实模型激活或完整层轨迹；缺材料、绑定/协议/执行器及身份故障非零退出、不 skip，证据与限制保留人工审议。
- [x] **增量与正式证据**：继承已审前置证据，仅执行本项新增验证及实际修改影响的直接回归，不重跑旧全量、旧长验证或同阶段已封存证明。合成验证及静态审阅稳定后集中真实组合，一次新参照供普通/trace 与多执行器复用；大历史选择/映射优先合成验证，不为其重复昂贵真实上游步进。源码外独立干净检出完成 ENV-A Debug/Release/core ASan+UBSan 新增增量及正式真实对照，无 skip、告警或非预期 sanitizer 报告，formal_clean、dirty=false、运行窗口身份稳定，不作性能论断。
- [x] **治理、知识与人工收尾**：P 草案、契约/决策、参照、生产、真实权重及最终证据/知识充分性保留人工关口。实现走本项短命分支，计算/量化提交携带有效 Oracle；合入前完成严格仓库检查与修改页引用核对。按 D0011 单源归档，最终获准后 --no-ff 合入，VERSION 仅随合并流程递增 patch，同提交同步 P/STATUS、knowledge 与 followups；不以测试通过或合入替代人工验收。

## 记录

### 范围与依据

- 直接前置为 [P0055](p0055-candidate-indexer-closure.md)、[P0057](p0057-ratio1-kv-closure.md)，均已结项，无移交；组合范式参考 [P0052](p0052-compressed-attention-closure.md) 及 D0044，不扩大 ratio-2 公开入口。遵守 D0039 的非逐层包装原则；模型常量及层映射只引用 [MODEL](../docs/MODEL.md)，环境限 [BUILD §1](../docs/BUILD.md#1-支持环境) ENV-A。
- 官方依据、显式历史、同源接线、候选映射、有限域、接口/观测、统一交付与真实绑定唯一归 [RATIO1_ATTENTION](../docs/RATIO1_ATTENTION.md)，取舍归 [D0050](decisions/d0050-ratio1-attention-composition.md)，均已获审。旧组件正文留原位，生产入口保持单次快照计算边界，不承担上游行生产、历史追加或跨步提交。
- 范围外：ratio-1 Reindex/Reuse 主注意力及跨层执行，跨步 runtime、缓存/session 所有权、历史容器与回滚，mHC/attn_norm、FFN/MoE、完整 Block/跨层前向、CED、通用 batch/prefill/任意 ratio 或 shape，生产加载器/新 pack、SIMD/CUDA/多卡及性能优化。P0005、只读镜像与冻结工件不变，不声明 minor 里程碑。
- 按 D0011 单源归档：新增契约只归 RATIO1_ATTENTION，取舍只归 D0050，实际交付后才向 MODEL §4 与 BUILD §7 登记覆盖/入口；本 P 只留范围、验收与证据指针，STATUS 只记状态。

### 最终证据

- **参照（已审）**，ENV-A：37方法有效覆盖跨三稳定窗、38次方法执行；首窗32方法中31通过，unoffset 接缝的 trace 比较辅助误报保留，随后仅五项修正/新增及一项比较器负控定向补证通过。参照实现起止不变，353份继承 ref/tests 材料未变；三类主 KV 接缝模拟改变 hidden，qr 串线在 N513 改变正式选择，同次调用/身份及真实末端 Inf/NaN 另证。独立期望、源码快照、原始流/summary/起止身份及开发探针披露见 `scratch/p0058-reference/reference-delivery.json`，SHA-256 `fa22a15c2428e6db2bf0ea2c6f39e0bced49225b115e75ced8e95b20d723ed54`；不追认最终源码全套单窗通过。Debug/Release configure-only 注册同入口，两个 sanitizer scope 不注册，证据见同目录 `registration-1793423709753546453/registration-report.json`。独立非数值审计 `audit-p0058-final-1793424405647374250.json` SHA-256 `6ad1526f27d8ce153b4dff11759ff0fb2619e8c6ce1f9527ee176384636c6993`，零错误/告警；明确保留原失败及按 fault 映射补证，拆分保留的四项已过子例不重跑。实际覆盖只归 MODEL §4；未执行旧套件、C++ build 或真实权重，不作性能论断。

- **生产（已审）**，ENV-A：Debug/Release/core ASan+UBSan 的12个新增原生结果、27方法共享上级对照及三类实际源码变体有效；受影响旧 C++ 路径27个原生直接回归、Release九个代表数值请求通过。旧43份参照和173份已封存参照工件未变，不复跑旧参照/真实证明。首次夹具类型与辅助常量编译失败、合法scale错拒、共享值碰哨兵、trace适配及ASan启动次序均保留，仅修实际影响并定向补证；正式candidate接缝审阅修正后源码稳定，跨窗结果不追认为最终全套单窗。交付 `scratch/p0058-production/production-delivery.json` SHA-256 `517c1bf509d67d3e8f8b74eb675045a4ded5af4260a9df7299b91bc6e9cf397a`，含源码快照、原始流/身份、窗口继承及限制；独立审计 `audit-production-1793428941113734307.json` SHA-256 `19fa31e48b9aa2938ff6e5ccef90611ebc22dd15979945639d56b713128f0f6c`，零完整性错误，七条告警仅为三份历史辅助失败与四页后验文档变化。生产/测试独立静态审阅无剩余核心阻塞；非阻塞共享重复例尾部限制只归 MODEL §4。无真实权重、formal_clean 或性能论断；本次用户审议接受生产证据及限制。

- **真实权重集成（已审）**，ENV-A：新增工具/执行器/独立夹具完成30方法有效覆盖、跨窗56次方法执行；只补失败与实际受影响项，初始辅助失败、指纹误报及一次并发工具修改导致的宽窗拒绝均保留，不追认为最终源码全套单窗通过。完整模型同快照 layer.20 五步工作树组合三配置普通/trace六模式通过，一份新组合参照共享六模式，全部原始stderr为空，内外源码/执行器身份稳定；实际覆盖与门禁精度唯一归 MODEL §4，运行入口归 BUILD §7。交付 `scratch/p0058-checkpoint/checkpoint-delivery.json` SHA-256 `0f33915d0274ccceffacbbe0f660074a8f7206115b742dff985a0383febe7d03`；真实报告 `real-1793432246955966527/report.json` SHA-256 `3d7e1d6a410f9b1c46342045ec39b1da52817e6870db5b526f8754bea0837fe0`，合成汇总 `synthetic-effective-1793432301332852635.json` SHA-256 `cb1eb65f436cbbf11db4f8ce4e4d0f5e9fcaaa830dda248e37e4b4b384f2b465`，均在同 scratch 目录。独立静态审阅的工具/执行器/测试实质问题均定向关闭；非数值审计 `audit-1793436022507706493.json` SHA-256 `1a89d47c896d17034dae609e071eafd09a536871e646173c454b5476edd17427`，当前完整性错误为零，保留两条历史无效宽窗及六条新增方法告警；独立短复核另核关键引用、来源与运行窗口，未重算数值，其 delivery 检查不等同全量工件封存。最终 `scratch/p0058-checkpoint/evidence-seal.json` 独占封存814份工件，SHA-256 `c14e9a72cfed18cb1833a94cc10a2777834dbe49bec58d7e7a6beb00e546b91a`；43份ref逐文件、173/934份前两阶段封存工件未变。不运行旧全量或旧真实证明；dirty=true、formal_clean=false，尚未进入源码外独立干净正式验收、提交/合入或结项，真实阶段人工关口保留。

- **独立干净正式证据（已审）**，ENV-A：受测提交 `3a42c62c346813a528a270fb4e99d97941ef8597` 的源码外独立克隆完成三配置构建/编译选项与9/9/8注册精确核对、12个原生结果、一次27方法scalar及一次30方法checkpoint合成，各新增套件在固定候选单窗通过，无error/skip或非预期sanitizer报告。正式真实五步三配置六模式同样通过，dirty=false、formal_clean=true，内外身份稳定；不重跑已审37方法独立参照、三类源码变体或旧直接回归。实际覆盖只归 MODEL §4。交付 `scratch/p0058-formal/formal-delivery-reviewed.json` SHA-256 `670e324833d483339606bb86d4a705eb5bec6a645c1e2af3d99ae8ae7452b237`，绑定26个命令窗及1027份工件；真实 `real-1793441956661606204/report.json` SHA-256 `2c4553af5114984c7b0e4be5634e79f16bd9d179474af2027e47808ae8a43959`。独立非数值审计 `independent-audit-1793445825710086110.json` SHA-256 `4e2853e0695d8f7040f2c88a27115c7c7249ec76ffdf0609ab2e78ba8bc07dbe`，13类检查全部通过、零失败/待完成；注册校验辅助的宽松项由实际原始JSON精确复核，首轮审计身份路径辅助误报仅改scratch并重新非数值核验，原失败与旧汇总保留，未改变候选或重跑数值。736份受测文件及前述三封存身份一致；最终 `scratch/p0058-formal/evidence-seal.json` 独占封存1038份工件，SHA-256 `e267a6fc649caec573dca2d6988dc6806f749ee80814f2dce2700ad55c31faf5`。用户已最终审议接受正式证据、知识处置与覆盖限制，并授权本地合入；受测候选身份永久保留，合并元数据不冒充重新运行的正式数值证据。

### 评审处置

- 2026-10-31：用户同意 ratio-1 Full 主注意力单步消费闭环范围并要求起草新 P；登记 draft。
- 2026-10-31：用户审议通过 P 草案并要求按 D0011 减负推进；转 active，形成单页契约与 D0050 提案。
- 2026-10-31：用户审议通过 RATIO1_ATTENTION 与 D0050 并要求推进实现；D 转 accepted，建立本项短命分支，进入独立参照与新增验证，后续人工关口保留。
- 2026-10-31：用户审议通过独立参照、37方法新增覆盖、三稳定窗证据、独立审阅/审计及覆盖限制，进入 C++ scalar、公共消费与新增生产验证阶段。
- 2026-10-31：用户审议通过生产实现、三配置增量、27方法共享对照、三类源码变体、必要直接回归、独立审阅/审计及覆盖限制，进入 layer.20 同快照真实绑定与贯通验证阶段。

- 2026-10-31：用户审议通过真实权重集成、30方法跨窗有效覆盖、真实五步六模式、独立审阅/审计、封存及覆盖限制，并批准在本项分支创建本地受测候选提交、开展源码外独立干净正式新增增量与真实对照；不授权合入、推送、打 tag 或结项，最终人工验收保留。

- 2026-10-31：用户最终审议通过独立干净正式证据、知识充分性、独立审计与全部已披露限制，并明确要求继续合入、无需再次弹窗确认；授权本地证据登记提交与 --no-ff 合并、按既有流程递增 patch 及同步结项，未要求推送或打 tag。

### 提交

- `3a42c62c346813a528a270fb4e99d97941ef8597` — 本地受测候选；包含已审实现、契约、阶段证据与批准记录，正式新增增量及真实对照均绑定此 SHA，受测 VERSION 为0.1.57。
- `f0bb4ba12c2a8745c72207edb4811d8648e64b3c` — 最终正式证据、覆盖登记与人工验收/合入授权记录；不改变受测实现。
- 本项 `Merge P0058` 提交 — 本地 --no-ff 合入 main，同提交完成 P/STATUS 终态、知识处置与合并流程 patch 递增至0.1.58；不把合并元数据视作重新运行的正式证据。

## 收尾

- 验收或停止依据：用户最终人工审议通过约定交付物、独立干净新增增量与正式真实六模式、独立审计/封存及全部覆盖限制，并明确授权本地合入。上述正式证据绑定受测提交 `3a42c62`，合入前严格仓库与修改页引用核对通过；本合并提交同步完成生命周期簿记，不以测试通过或合并本身代替人工验收。
- 知识处置：updated；长期组合契约归 [RATIO1_ATTENTION](../docs/RATIO1_ATTENTION.md)，取舍归 [D0050](decisions/d0050-ratio1-attention-composition.md)，实际覆盖及限制归 [MODEL §4](../docs/MODEL.md#4-精确性链条)，运行入口归 [BUILD §7](../docs/BUILD.md#7-测试清单)。独立参照、生产、真实与正式证据的原始记录及封存按本页指针保留，不复制算术或扩大真实激活/运行时/性能结论；用户已审议知识充分性。
- 剩余义务：无本项范围内未交付或阻塞义务，followups=[]；ratio-1 Reindex/Reuse 主体、runtime/cache、完整层/模型、目标机/GPU与性能仍属既定范围外，不因本项结项自动承诺。
