---
id: P0064
title: 建立单序列 ratio-1 Full Attention 残差子层、跨步统一提交与 layer.20 真实权重闭环
status: completed
created: 2026-11-04
updated: 2026-11-05
knowledge: updated
docs: [docs/RATIO1_ATTENTION_SUBLAYER.md, docs/MHC.md, docs/SWA_SUBLAYER.md, docs/RATIO1_ATTENTION_RUNTIME.md, docs/RATIO1_KV.md, docs/RATIO1_ATTENTION.md, docs/MODEL.md, docs/BUILD.md]
bench: []
decisions: [D0011, D0035, D0039, D0053, D0056]
followups: []
---

## 意图

接续已结项的 P0063，把 ratio-1 Full runtime 接入显式上游 pre 与残差流，建立与 FFN 对等的 Attention 半层。同一 P 交付独立 Python 组合参照、C++ scalar 与 layer.20 真实权重连续步进；新增价值是残差接线与持久状态的统一失败边界，不扩成完整 Block 或多层调度。

## 验收

- [x] **草案审议**：用户已通过本项范围与草案，转 active，进入差异契约/决策阶段；不视为后续阶段批准。
- [x] **契约与决策审议**：[RATIO1_ATTENTION_SUBLAYER](../docs/RATIO1_ATTENTION_SUBLAYER.md) 与 [D0056](decisions/d0056-ratio1-attention-sublayer-commit.md) 已获用户审议，D accepted，从结项 main 建立本项分支进入独立参照；后续人工关口保留。接口、域与存储只归契约，理由只归 D。
- [x] **独立组合参照与同次接线**：契约 §1～§3 的新参照、独立组件期望与两窗27方法有效证据及披露限制已获用户审议，进入 C++ 生产 scalar。incoming_pre、本次 pre 去向、normalized 同源驱动与原残差回写的实际覆盖只归 MODEL §4，旧 oracle 不改。
- [x] **边界与错误检出**：覆盖空状态首步、非默认 pre、连续推进、窗口未满/首次淘汰/跨界及选择上限后的代表消费。错 pre/残差、漏或错 norm、双路行与注意力输入不同源等须有同材料正确基线；数值类错误须完成求值并改变残差、状态有效载荷或正式共享结果，拒绝、崩溃、执行器故障或仅改进度不算数值检出。提前提交用失败保护验证；长历史优先私有小尺寸共核心/合成材料，不重铺旧检索证明。
- [x] **生产与整体交付**：契约 §4 的完整模型公共入口直接对照已审新参照；验证联合预检、容量/计数/存储、输入/尾部保护、资源及完整 MXCSR。只提取必要私有接缝并补实际受影响直接回归；旧公共语义、数值域与认证预算不变，不复制完整历史或先提交再撤销。
- [x] **后段失败与重试**：按契约 §2、§4.2 覆盖 attention 成功后 hidden 被 hc_post 拒绝、后段运行失败及适用认证耗尽；全部正式状态/输出/观测不变，外部拒绝时全部调用方存储不变，运行失败仅有效工作区可变，修正后原状态/同输入重试匹配无失败路径。最终残差沿旧合法域，不加末端全有限筛选；注入不冒称自然全链可达。
- [x] **layer.20 真实闭环**：按契约 §5 同快照绑定，新增 hc/attn_norm 校验；以记录的人工残差/显式 pre 从空状态至少连续五步实际调用新入口，工具不代做状态更新。一次新组合参照比较完整有效状态、全部正式结果及获审接缝，缺材料/绑定/协议/执行器/身份故障非零退出、不 skip；不拼旧报告，不把前步输出当作下步 token 输入，不称真实模型激活或跨层连续前向。
- [x] **增量与正式证据**：继承未受影响的已审组件证据，只运行新增与实际受影响直接回归，不复跑旧全量/旧长验证或已封存证明。合成及静态审阅稳定后集中真实组合，一次新参照供获审普通/观测及多执行器复用。ENV-A 源码外独立干净检出完成 Debug/Release/core ASan+UBSan 新增增量及完整形状正式真实对照，无 skip、告警或非预期 sanitizer，formal_clean、dirty=false、运行窗口身份稳定；严格 sanitizer 仅标记子进程，原失败/继承限制如实保留，不作性能论断。
- [x] **知识与人工收尾**：参照、生产、真实权重及最终证据/知识充分性保留人工关口；实现从结项 main 建本项短命分支，计算/量化提交具有效 Oracle。合入前严格仓库检查与修改页引用通过；最终获准后 --no-ff 合入，VERSION 仅随合并流程递增 patch，同提交同步 P/STATUS、knowledge/followups，测试通过不代替人工验收。

## 记录

### 范围与依据

- 前置 [P0063](p0063-ratio1-reuse-attention-runtime-closure.md) 在 `e3106cf` 合入/结项，followups 为空；本项是新批准方向。计算依赖 [P0061](p0061-ratio1-attention-runtime-closure.md) 与 [P0035](p0035-mhc-rmsnorm-oracle.md)/[P0036](p0036-mhc-rmsnorm-scalar.md)，[P0043](p0043-swa-attention-sublayer-closure.md)/D0035 供残差半层先例，旧证据继承。
- 唯一新增规则见 [RATIO1_ATTENTION_SUBLAYER](../docs/RATIO1_ATTENTION_SUBLAYER.md)，理由见已审 D0056；官方依据、模型常量及 ENV-A 经契约路由。从 `e3106cf` 的 main 建立 `p0064-ratio1-attention-sublayer-closure` 进入独立参照；沿 D0039，layer.20 只作测试绑定，不形成逐层专用生产包装。
- 按 D0011，旧契约保留原位；MODEL §4/BUILD §7 在实际交付后登记覆盖/入口，P 只留验收/授权与证据，STATUS 只记状态；knowledge 在最终收尾前保持 pending，现经独立知识复核并依据用户授权登记 updated。
- 范围外：FFN/MoE、完整 Block/模型，Reindex/Reuse 残差子层、三模式协调/多层调度、跨层事务/连续 hidden、共享所有权框架、ratio-2 Reuse runtime、持久化/换出/截断/回滚重放、prefill/batch/多序列/任意 ratio 或 shape、生产加载器/新 pack、SIMD/CUDA/多卡与性能优化。P0005、只读镜像与冻结工件不变，候选阶段 VERSION 不变、仅合并流程递增patch，无 minor 里程碑；范围外不自动成为本项义务或后续承诺。

### 最终证据

- **独立参照（已审）**，ENV-A：新组合普通/trace 共核心、独立 mHC/RMSNorm 与 Full runtime 组件期望及27方法有效覆盖到位。原始 stdout/stderr、0600 环境、命令与849份源码起止副本归 `scratch/p0064-reference/window-wt8lwq6a/`、`window-yrl7rad_/`，两窗稳定；首窗27方法24过、3方法4个强制残差差异断言失败（196.619555秒），仅修三方法核正式 current KV/窗口载荷差异并补3/3（32.167263秒）。core/support/独立期望及其余24方法身份继承，原失败保留，不称最终源码全套单窗通过；实际覆盖/限制只归 MODEL §4。
- 汇总 `scratch/p0064-reference/reference-effective-delivery.json`（SHA-256 `3c113c031054f797ad99f3e1d415136a61c6c31c5b9c9e744dc8e7a49defbed2`）；定向修复 AST 与旧48份 oracle 字节未改核对归同根 `targeted-repair-identity.json`、`targeted-window-audit.json`。首个辅助 AST 比较误用行号键而失败，修为忽略位置后核验通过，无数值重跑；独立非数值审计 `independent-reference-audit.json`（SHA-256 `5d6f9a0df810170153c47e3662cf20df7d89f2af12f8b3db66d1dcaaca928d8a`）核原始工件、两窗继承及后置知识登记无阻塞，同根 `final-evidence-seal.json` 封存；用户本次已通过参照及证据/限制审议，不重跑已过验证。
- 注册核对归同根 `registration-2kt_v8mc/`，仅 Debug/Release 各一新入口，两个 sanitizer scope 为零；源码外只配置/列举，无 C++ 构建或旧测试。真实 CLI 未匹配/未知 suite/未知选项均 rc2，原始流及精确诊断归 `cli-negative-mqqwi714/`，内部 CLI 正控/空集/混合未匹配另由新增测试覆盖。以上参照证据均为开发 dirty=true、formal_clean=false，未读取真实权重；本次获审后进入生产 scalar。

- **生产 scalar（已审）**，ENV-A：公共入口、必要私有未提交/提交接缝、三配置新增原生12结果、一次20/20共享上级对照、三类实际 TU 变体及六项 Full runtime 直接回归到位。全部有效窗859源码起止稳定，执行窗180产物稳定，无 skip/非预期 sanitizer；有效构建/注册/flags归 `scratch/p0064-production/build-rdeq9843/`，数值归同根 `native-x4s4apgv/`、`parity-i3ylx9tx/`、`direct-5_ddxz03/`、`sensitivity-9xbhtznc/`。原始流/命令/私密环境及源码副本随各窗；实际覆盖/限制只归 MODEL §4，复现入口只归 BUILD §7。
- 原 `build-wt8nkyjs/` 因新私有 helper 缺 detail 符号可见性而失败；补 using 后 `build-tgqwtovm/` 编译 rc0，但测试未用参数告警未过无告警门，仅删参数名后续建三配置通过。构建前静态修正测试常量/const-span、无效 alias、状态副本重绑/短容量尾部假失败与协议/身份/sanitizer 门禁，未改已审 oracle。汇总 `production-evidence-index.json`（SHA-256 `09390b6c9d4c6b478f60137eed9fd89cce9920c73bafa915a420476952864c5c`），独立非数值审计 `independent-production-audit.json`（SHA-256 `e6cd36d6e0f6aabf099ff56983ea55822b5409a84c108f9243bc6355e9d6e43d`）核原始工件/身份、严格子进程配置及知识登记无阻塞，同根 `final-evidence-seal.json` 封存；均dirty=true/formal_clean=false，未读真实权重，不宣告正式干净证据；用户已审议通过本阶段、证据及披露限制，进入真实权重集成。

- **layer.20 集成（已审）**，ENV-A：新增绑定工具/测试执行器与增量门禁到位，三配置仅增编一个新目标，构建/flags/精确注册归 `scratch/p0064-checkpoint/build-n4m8_mu8/`；旧180产物不变，仅新增六产物。合成归同根 `synthetic-tqh90mu4/`、`synthetic-6bbkyzn1/`：首25方法24过、1个 row-shape 负例把 scale 的 shape 字段改为原合法1,1而失败（775.681979秒）；仅改非法1,2并收紧负控自身AssertionError/非有限HC具体诊断后补实际受影响8/8（488.894949秒）。独立AST核49单元中仅三变、其余46与依赖不变，17方法继承首窗，与补窗组成25有效覆盖/33次执行，不称最终源码单窗全套；原失败/raw不覆盖。独立非数值审计 `independent-synthetic-audit.json`（SHA-256 `d7d0b6bd9910578f51a9b94cabbd709dd15bbc71e821a8709aee86b28096c3cf`）核起止身份、raw/权限、严格子进程及生产封存继承无阻塞；覆盖/限制只归 MODEL §4，入口只归 BUILD §7。
- 完整形状同快照真实组合归同根 `real-lp1iupz4/`，报告 `real-report.json`（SHA-256 `0c22804f9c63a30196c161359c05ddc1588b1805da116c0da0cdc62d59d5d855`）；一次新五步组合参照与一次 wo_a 转换/完整核验供三配置普通/观测共享，七子进程rc0、stderr空，窗口3871.699492秒仅记执行成本，不作性能论断。构建及三执行窗863源码稳定，执行窗186产物、外层脚本与预载起止稳定；仍dirty=true/formal_clean=false，不替代固定候选干净证据或人工验收。静态审阅修复输入交织解码、实际别名身份链、HC拓宽副本只读保护、sanitizer继承隔离与有效负控，归 `static-review-record.json`；此前测试作者五项非数值开发检查未纳入集中有效证据，未重跑已审参照/生产/旧全量。有效交付索引 `checkpoint-effective-delivery.json`（SHA-256 `47a8e55dfb0c3e6694ddc05ffc899ead0b0669019db3b65aa33843dd180ea8bb`）；真实独立非数值审计 `independent-real-audit.json`（SHA-256 `03087513213e30c4e2012014909a0b214c4040820a9a696598f3e8c26b02e764`）核24载荷/实际dtype、原始工件、严格子进程、身份与后置知识无阻塞。四窗完整性索引、修改页引用/锚点与严格仓库检查归同根；用户已审议通过集成证据及披露限制并要求继续合入、完结生命周期，进入固定候选与独立干净正式增量验证。

- **固定候选正式验证**，ENV-A：`82f74b1` 已审实现/集成候选在源码外独立干净检出全新构建 Debug/Release/core ASan+UBSan 三配置六目标，无告警；新增12原生、六 Full runtime 必要直接回归、一次20/20共享上级对照及checkpoint25/25单窗通过，无skip/非预期sanitizer。完整形状新进程 `formal` 五步六模式938,520项通过，formal_clean=true、dirty=false，七子进程rc0且stderr空；一份新组合参照与一次wo_a转换/完整核验共享，窗口3912.201686秒仅记执行成本。六阶段863源码起止稳定、执行期192产物与外层脚本/预载稳定，原始流/私密环境/源码副本归 `scratch/p0064-final/{build,native,direct,scalar,checkpoint,real}/`；正式报告 `real/detail/real-report.json`（SHA-256 `404884c804ac26b59f231a680eaf5fe097a2e471e157449230edb3d26705b38a`），索引 `formal-evidence-index.json`（SHA-256 `8d25f9c3963424cd9d4456efbb43fb778c061f30704a071ed46b91374ae5c0dd`）。候选仅为暂存空白门清理新参照EOF一空行，整文件AST一致，702非知识文件中701字节同、1项EOF例外归 `candidate-inheritance.json`/`oracle-eof-identity.json`；旧ref套件及三TU变体按身份继承，不复跑。独立增量非数值审计 `independent-increment-audit.json`（SHA-256 `9b8554d3c15fc0f35e069e5f0052965ba85e01f076f1f835b9764affb252d110`）核原始工件/严格配置/继承无阻塞，正式真实及知识充分性独立复核 `independent-formal-real-audit.json`（SHA-256 `11eb278ba68b9d2bd57dcaaafc8d12c62d22448f558e55410064871e396e4272`）无证据或知识阻塞；长期知识路由充分，完成合并簿记后范围内剩余义务为空。按用户事先明确授权据此继续合入结项，不称用户已逐项亲审该新正式证据。

### 评审处置

- 2026-11-04：用户同意残差半层范围并要求起草，登记 draft；随后审议通过草案，按 D0011 转 active 并起草差异契约/D0056。用户再审议同意契约与决策并要求继续实现，D 转 accepted，从结项 main 建立本项分支进入独立参照；用户审议通过参照、两窗27方法有效证据、独立审计及披露限制，要求继续实现，进入生产 scalar；本次再审议通过生产、三配置增量/共享对照/源码变体、独立审计及披露限制，要求继续推进 layer.20 真实权重集成；随后用户审议同意 layer.20 集成、有效证据及披露限制，明确要求继续合入并完结生命周期，授权本轮准备固定候选、执行约定的独立干净正式验证，在无阻塞且知识/剩余义务处置充分后 --no-ff 本地合入并同步结项；不以尚未产生的正式结果冒充已经获审，不授权 push/tag，若发现未解决阻塞则停止合入并报告。

- 2026-11-05：固定候选82f74b1的干净新增验证与formal五步六模式完成，独立增量/真实证据及知识复核无阻塞；按用户先前明确授权完成充分性核定，范围内无剩余义务，P记completed、knowledge记updated、followups=[]。P/STATUS与VERSION 0.1.63→0.1.64同步在本地 --no-ff 合并提交中完成；保留所有历史失败和覆盖限制，不称用户另行逐项亲审该新正式证据，未push/tag。

### 提交

- `82f74b1`：已审实现/集成固定受测候选，包含差异契约/D0056、覆盖/入口及阶段授权；新参照仅EOF空白清理、整文件AST不变。`e563264`：正式证据登记，仅修改 MODEL/P/STATUS，702份非知识Git blob与候选一致。本地 `Merge P0064` 以 --no-ff 合入，同提交完成P/STATUS终态与VERSION 0.1.63→0.1.64；代码及已过数值按身份继承，未push/tag。

## 收尾

- 验收或停止依据：参照/生产/集成及披露限制已获用户逐阶段审议；按用户明确授权，82f74b1的独立干净12原生/六直接回归/20共享/25合成与formal_clean五步六模式938,520项通过，独立正式证据及知识复核无阻塞，完成本地合入与生命周期收尾。e563264仅登记知识，受测代码身份继承，不复跑已过数值。
- 知识处置：updated；长期接线/交付契约归 [RATIO1_ATTENTION_SUBLAYER](../docs/RATIO1_ATTENTION_SUBLAYER.md)，覆盖/限制归 [MODEL §4](../docs/MODEL.md#4-精确性链条)，入口归 [BUILD §7](../docs/BUILD.md#7-测试清单)，取舍归 [D0056](decisions/d0056-ratio1-attention-sublayer-commit.md)；原始证据、独立审计及身份归上述封存，知识路由充分。
- 剩余义务：无；followups=[]。范围外方向不构成本项剩余义务；P0005环境阻塞保持原项，不新造接收义务；保留历史失败、补证与覆盖限制，未push/tag。
