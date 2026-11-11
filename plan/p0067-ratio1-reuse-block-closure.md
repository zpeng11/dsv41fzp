---
id: P0067
title: 建立单序列 ratio-1 Reuse 完整 Block、整块统一提交与 layer.21 真实权重闭环
status: completed
created: 2026-11-07
updated: 2026-11-12
knowledge: updated
docs: [docs/RATIO1_REUSE_BLOCK.md, docs/MODEL.md, docs/BUILD.md]
bench: []
decisions: [D0059]
followups: []
---

## 意图

接续已结项的 P0066，把已审 ratio-1 Reuse Attention 残差子层与既有 FFN 子层组成第二个完整 ratio-1 Block。交付独立 Python 组合参照、C++ scalar 与 layer.21 真实权重闭环，证明 Attention→FFN 接缝、整块成功后的统一提交及 layer.21 FFN 真实绑定；不扩成 Reindex 残差子层/Block、双层连续前向或完整模型。

## 验收

- [x] **草案审议**：用户已同意完整 Reuse Block 范围及“完整形状真实默认 1 步、上限 2 步”的门禁并要求开始推进；本项转 active，进入契约/决策审议阶段，后续人工关口保留。
- [x] **契约与决策审议**：[RATIO1_REUSE_BLOCK](../docs/RATIO1_REUSE_BLOCK.md) 与 [D0059](decisions/d0059-ratio1-reuse-block-composition.md) 已获用户审议同意，D 转 accepted，从结项 main 建立本项短命分支进入独立参照；后续人工关口保留。接口、域与存储只归契约，取舍只归 D；旧公共语义不变。
- [x] **独立组合参照与同次接线**：契约 §1～§3 的普通/最小观测共核心参照、独立组件期望及小尺寸有效覆盖获用户审议，进入 C++ scalar；旧 oracle 不改，实际覆盖/限制只归 MODEL §4。
- [x] **边界与错误检出**：覆盖规范空状态、非默认 pre、错 Attention→FFN 残差/pre、错 mode/state/shared/selection、漏或错两个子层的 hc/norm、错 layer.21 Attention/FFN 材料及 FFN 后段失败；数值类错误须实际求值并改变正式残差、state、current KV 或接缝，拒绝/崩溃、执行器故障或仅改进度不算数值检出。不重复既有 Reuse 消费和 FFN 算术证明。
- [x] **生产与整体交付**：契约 §4 的完整模型公共入口直接对照获审新参照；两个参数组、共享主行/选择载荷、联合预检、存储范围分离、容量/溢出、资源与完整 MXCSR 成立；必要私有提取补实际受影响直接回归，旧公共行为不变。
- [x] **后段失败与重试**：覆盖 Attention 成功后 FFN 拒绝/失败及适用认证耗尽，检验全部正式状态/结果/观测保护、稳定材料下原状态同输入重试，以及已成功的上游 layer.20 不回滚；注入不冒称自然全链可达。
- [x] **layer.21 真实组合闭环**：按契约 §5 同快照绑定并核 layer.21 Attention 与 FFN 的真实层身份、名字/dtype/shape、载荷区间、分片来源及有界读取；shared/selection 来自 layer.20 正式结果，可按 P0066 已审身份继承，C++ 可在同次运行实际执行 layer.20 Full runtime 后交给本层，但不执行 layer.20 FFN、不冒称双层连续 hidden 或 CED 来源。以真实 layer.21 权重、人工残差/显式非默认 pre 和同源交接材料实际求一份新 Python Reuse Block 参照，比较完整本层 state、全部正式结果及 Attention→FFN 两个新接缝；工具不代做状态更新、不手造历史/选择、不以当前 C++ 结果作标准答案、不拼旧报告冒称本层新求值。
- [ ] **增量与证据继承**：当前已通过证据作为基线，只运行新增及实际受影响直接回归；ENV-A 源码外干净固定候选完成 Debug/Release/core ASan+UBSan 增量，无 skip、告警或非预期 sanitizer。完整真实权重对照不是逐 commit 门禁，可先形成可构建候选再对固定候选验收。P0065 的 FFN/layer.20 Block 五步真实与 P0066 的 Reuse Attention 五步真实按实际源码/依赖/产物身份继承；失败及 dirty/formal_clean 原始标记不改，不重跑旧全量或五步 Block。
- [x] **一次集中真实验证与成本**：绑定、合成及静态审阅稳定后，先做元数据预检和绑定/转换干跑；披露最终执行矩阵与预算，获核定后才在源码外干净固定候选安排一次集中完整形状真实对照。默认只执行 **1 步**，上限 **2 步**；同一候选、同一份绑定/转换与一份新 Block 参照供 Release 普通/trace 共享，不默认三配置×普通/trace 六模式全矩阵，不默认开发/正式各跑一次。1 步整进程组硬上限 2.5 小时，2 步 4.5 小时；到限停止，不自动重试、延长或扩成 5 步。formal_clean、dirty=false 与运行窗口身份稳定；缺材料、短读、绑定/协议/执行器、身份或核定模式缺失非零退出、不 skip；严格 sanitizer 仅指定子进程。通过后仅知识/状态/版本登记变化不触发完整重跑；数值、绑定或依赖变化时先界定失效证据，再定向补证。
- [x] **知识与人工收尾**：参照、生产、真实权重及最终证据/知识充分性保留人工关口，测试通过不代替批准。实际交付后才登记 MODEL §4/BUILD §7；计算提交具有效 Oracle，合入前严格仓库检查、差异格式与修改页引用通过。最终获准后 --no-ff 合入，VERSION 仅随合并流程递增 patch，同提交同步 P/STATUS 与 knowledge/followups。

## 记录

### 范围与依据

- 前置 [P0066](p0066-ratio1-reuse-attention-sublayer-closure.md) 已在 `9030d52` 合入/结项且 `followups=[]`；[P0065](p0065-ratio1-block-closure.md) 已在 `ecee4d1` 合入/结项。本项只完成 Reuse 半层到完整 Block 的组合，不接收其已处置的长验证重复义务。
- 计算依赖 [P0037](p0037-ffn-sublayer-closure.md) 的 FFN 子层与 [P0066](p0066-ratio1-reuse-attention-sublayer-closure.md) 的 Reuse 残差子层；组合先例为 [P0065](p0065-ratio1-block-closure.md) 的 ratio-1 Full Block 与 [P0044](p0044-swa-block-closure.md) 的 Block 契约分层。
- 拟新增规则唯一归 `docs/RATIO1_REUSE_BLOCK.md`，取舍只归拟建 D0059；两者尚未产生，front matter 不填悬空引用。官方依据、模型事实、ENV-A 及既有数值/借用契约经该页路由，旧正文保留原位。
- 按 D0011，验收引用新契约章节，不在 P/D 重复接口、域、存储或权重清单；MODEL §4/BUILD §7 仅在实际交付后登记覆盖/入口。layer.21 只作测试绑定，沿 D0039 不形成逐层生产包装；knowledge 保持 pending，待最终充分性核定。
- 范围外：Reindex 残差子层或 Block、layer.22/23 逐层专用包装、layer.20→21 双层连续前向、ratio-2 压缩 Block、Engram、CED 全局 KV 来源闭环、多层 forward/三模式调度、跨层事务或共享所有权、token decode loop、prefill/batch/多序列/任意 ratio 或 shape、生产加载器/新 pack、SIMD/CUDA/多卡及性能优化。无优化快路径、性能开关、bench 论断或 minor 里程碑；只读镜像、冻结工件与 P0005 环境阻塞不变，候选阶段不改 VERSION。范围外不自动成为后续承诺。

### 成本与门禁依据

- P0065 已完成的开发真实窗 `scratch/p0065-checkpoint/real-r9pu1i84/`：外层 35,284s（9h48m），其中 5 步 Python Block oracle 32,576s（9h03m，92%），3 配置×普通/trace C++ 执行器 1,770s（29m，5%），其余绑定/转换/比较约 938s。`stage.stderr` 记录单步 oracle 6,569/6,503/6,481/6,476/6,546s。
- P0064 Full Attention 子层 oracle 约 496s/步；P0065 完整 Block oracle 约 6,515s/步，故 FFN/MoE Python 参照约 6,000s/步，是主要成本。P0066 Reuse Attention oracle 约 448s/步。据此估算 P0067 完整 Block 单步约 6,450s；若照 P0065 跑 5 步约 9 小时。
- 因此本项完整形状真实默认 1 步（约 2 小时，含绑定/转换/Release 执行）、上限 2 步（约 4 小时），不复制 P0065 五步门禁；5 步 Block 连续性按身份继承 P0065/P0066，并在 MODEL §4 披露“非 5 步 full-shape Block 连续性、只覆盖当步路由选中专家”的限制。
- P0065 的 formal clean 五步尝试曾停在 `conversion_done`、0 个 oracle step；本项改以干净候选上的 1 步 formal_clean 真实窗作为新增组合证据，降低同一长跑风险。若后续要求 5 步，须在启动关口重新核定预算（约 9～10 小时），不自动升级。
- 成本只用于验收排期，不是性能测量或引擎性能论断。

### 评审处置

- 2026-11-07：用户同意本项范围与“1 步默认、2 步上限”门禁并要求开始推进；草案审议通过，转 active。已建立 [RATIO1_REUSE_BLOCK](../docs/RATIO1_REUSE_BLOCK.md) 与 D0059（proposed），待用户审议后建分支进入独立参照。
- 2026-11-07：用户审议同意差异契约与 D0059，D 转 accepted；从结项 main 建立 `p0067-ratio1-reuse-block-closure`，完成独立 Python 组合参照与参照测试，进入参照审议关口。
- 2026-11-07：用户审议同意 Python 组合参照与 11 方法证据，要求继续实现；已补 Reuse 子层私有 metadata/contents/未提交求值/无失败提交接缝，新增 C++ Block 公共入口、小尺寸组合合同与完整模型 consumer，进入生产 scalar 关口。
- 2026-11-07：用户要求继续推进；已补完整模型零权重 consumer、MXCSR 保持与 FFN 后段溢出失败/原状态重试。
- 2026-11-07：新增 layer.21 联合绑定执行器 `df_ratio1_reuse_block_ckpt_exec`（`run-block` 模式）及零材料合成协议探针；真实一步 Python/C++ 对照已在后台启动，预计约 2 小时，完成前不登记通过。
- 2026-11-11：零材料合成协议测试 `block.ratio1_reuse_block.ckpt` 已注册并通过（0.11s）；首次真实一步对照因 Python 全专家表物化为 int tuple 触发 cgroup OOM（anon-rss 约 666GB），不计通过。参照进程未改 `ref/`；仅在 scratch 探针中把 `ref.expert._encoded_sequence` 的 bytes 输入保留为 bytes，并以单专家 same-input 对照核数值一致（equal=True），随后以约 13GB RSS 重跑。
- 2026-11-11：字节化重跑先后在源记录十六进制解码和 `I8` dtype token 处失败（未进入 C++ 比较，不计通过）；已补源记录解码、局部 `I8 -> i8` 映射与 expected 缓存。
- 2026-11-11：真实一步 worktree 对照通过（非 formal_clean）：完整模型形状、1 步、ffn_i=2304/ffn_e=384，19 项逐位比较 0 失败。Python 参照一次求值后缓存；C++ 执行器实际跑 layer.20 source + layer.21 Block。期间修复 FFN hc 宽度化向量的悬空 span（此前表现为 `projection prefix sum`）；debug 移除后以干净可执行文件重跑仍 0 失败。
- 2026-11-11：并行会话改写工具/执行器导致先前的开发窗在 oracle 完成后身份校验失败（6,528.7s、未进入 C++ 比较，不计通过）；重建后零材料协议、Python 参照、contract、consumer 四入口全过（96.57/0.85/5.96/0.10s）。当前候选为收敛入口加转换独立核验、起止身份窗口与 formal 记录。
- 2026-11-11：候选提交 `1e19819`（`check_repo` E=0 W=0 I=0）；源码外干净检出 `/tmp/p67clean` 与外置 Release 构建。formal 1 步 trace=0 通过：pass/formal_clean=true、dirty=false、git_sha=1e19819、version=0.1.66；19 字段组 / 28,016 项 0 失败；两角色 wo_a 各 33,554,432 元素独立 dequant 核验；起止身份一致，budget=9000s。报告 `scratch/p0067-formal-20261111/formal-report.json` SHA-256 `0ffca9bce9a3720a0d843200c91488f77ca3131bd63b7a7934ac2417dd44033b`。
- 2026-11-11：trace=1 两接缝按位一致（`attention_residual_bf16` 20,480 项、`attention_pre_bits` 4 项），`scratch/p0067-formal-20261111/seam.json` SHA-256 `816e31644b7ba63ad8ce8524b60491a56e02c32b6970122869f51a860bcbf2a8`；参照为已审 Attention 残差子层 trace 核心，与 Block Attention 半层同核。
- 2026-11-11：同一候选干净增量：Debug 4/4（96.57/6.21/31.83/0.56s）；ASan+UBSan 显式 libasan preload 下 contract/consumer/ckpt smoke/Python 参照全过，无非预期 sanitizer；plain ctest 未加 preload 的 3 项失败为 loader order，不计 sanitizer 发现。记录 `scratch/p0067-formal-20261111/increments.txt`。
- 2026-11-11：C++ 边界补证：新增 shared 主行/attention hc/norm/layer.21 attention 材料/FFN hc 的数值检出与 selection slot/position、short FFN norm 的结构拒绝；FFN norm/material 在私有零 MoE 夹具中不可数值分离，限制保留。Release/Debug/ASan+UBSan 通过。
- 2026-11-12：用户确认继续第 3、4 项。按已交付在 [MODEL §4](../docs/MODEL.md#4-精确性链条) 登记 `df::block::ratio1_reuse_block_step`、layer.21 工具/执行器与 `ref/ratio1_reuse_block.py` 三行覆盖/限制，在 [BUILD §7](../docs/BUILD.md#7-测试清单) 登记参照、三配置 scalar 与 ckpt 三行复现入口；knowledge 由 pending 转 updated。合入与生命周期收尾见下。

### 最终证据

- **独立组合参照（已审）**：新增 `ref/ratio1_reuse_block.py`、`tests/block/ratio1_reuse_block_expected.py`、`ratio1_reuse_block_test_support.py` 与 `test_ratio1_reuse_block.py`；11 方法小尺寸五步链、普通/trace 共核心、错误 FFN 接缝/错 pre、FFN 元数据先检、FFN 失败不返回部分结果及冻结输出全部通过（94.178s）。未改旧 oracle，未读真实权重。
- **layer.21 绑定执行器（已完成）**：新增 `tests/block/ratio1_reuse_block_ckpt_exec.cpp`，在 P0066 的 layer.20 Full runtime → layer.21 交接基础上增加 FFN 行/参数、`run-block` 分支与 Block 结果输出；`tests/tools/test_ckpt_ratio1_reuse_block.py` 零材料合成协议测试通过（CTest 0.10s），核 37+61 行顺序、run-block 响应字段与有限输出。真实一步由正式入口 `tools/ckpt_ratio1_reuse_block.py` 在源码外干净候选上完成 formal，见下。
- **真实一步 worktree 对照（通过，非 formal_clean）**：ENV-A 工作树；正式入口已收敛为 `tools/ckpt_ratio1_reuse_block.py`，使用同一 `expected.json` 缓存复跑 19 项 0 失败；`scratch/p0067-real/tool-test/report.json` 与 `work9/report.json` 同哈希。`scratch/p0067-real/work9/report.json` SHA-256 `3afc60b7f3bad3d05fd65c6b4617f11ec05da117cfb34b4a1851f8c882c1536e`，`expected.json` SHA-256 `687faeb7887158fd3b39fcd9041ba53e3a9cd8b72a4303a3ccb667fa846a887b`，descriptor `47138123b23fa429efc458c4eb46045af3fed86a80ec38c2e44b8434f38595a7`，inputs `cf6291c4262ed2b90f6b43e8a1a4e7cb4efeaaf409abbb07552c3a05a67057dc`，执行器 `1714892d3a5af5b0687d4bf4a550cb1a52a32e820d849557ae11a1ff812333c3`。19 项 0 失败；layer.20 shared/selection 与 P0066 正式记录一致。限制：worktree/dirty、非 formal_clean；仅 1 步；Python 参照以 bytes-backed 专家序列运行（8 专家 same-input 对照全部一致）；未做干净候选/三配置增量。**该窗为开发证据，不作最终验收**。
- **formal 一步真实（`1e19819`，源码外干净候选）**：候选提交 `1e19819` 经 `check_repo` E=0；`/tmp/p67clean` 干净检出、`/tmp/p67build` 外置 Release。`tools/ckpt_ratio1_reuse_block.py --stage formal --steps 1` 通过：pass=true、**formal_clean=true**、dirty=false、git_sha=`1e19819`、version=0.1.66、budget=9000s；完整形状 `5120/1280/64/512/8/1024/32/128`、`ffn_i=2304/ffn_e=384`；19 字段组 / **28,016 项**（28,010 数据 + 6 meta）0 失败；source/reuse wo_a 各 33,554,432 元素独立 `ref/dequant` 核验通过；起止身份一致。报告 `scratch/p0067-formal-20261111/formal-report.json` SHA-256 `0ffca9bce9a3720a0d843200c91488f77ca3131bd63b7a7934ac2417dd44033b`。限制：`reference_source=cached`（新 Block 参照在 worktree 窗求值一次，`expected.json` SHA `687faeb7…`，formal 复用同一份而非二次求值）；`ref.expert._encoded_sequence` 为 bytes-backed 运行时覆盖（8 专家 same-input 已核一致）；仅 1 步，无 5 步连续性。
- **Attention→FFN 两接缝（trace=1）**：`attention_residual_bf16` 20,480 项、`attention_pre_bits` 4 项按位一致；`scratch/p0067-formal-20261111/seam.json` SHA-256 `816e31644b7ba63ad8ce8524b60491a56e02c32b6970122869f51a860bcbf2a8`。参照为已审 `ref/ratio1_reuse_attention_sublayer._run(trace=True)`，与 Block Attention 半层同核。
- **三配置增量（`1e19819`）**：Debug 4/4（96.57/6.21/31.83/0.56s）；ASan+UBSan（`LD_PRELOAD=libasan.so`、`detect_leaks=1`、`halt_on_error=1`）contract/consumer/ckpt smoke/Python 参照全过，无非预期 sanitizer；未加 preload 的 plain ctest 3 项失败为 loader order，不计 sanitizer 发现。记录 `scratch/p0067-formal-20261111/increments.txt`。
- **C++ 边界补证（`tests/block/ratio1_reuse_block_contract.cpp`）**：新增 shared 主行、attention hc/norm、layer.21 attention 材料、FFN hc 的数值检出——实际求值并要求正式残差/state/current KV 或 trace 接缝改变；新增 selection slot 越界、selection position 不符、short FFN norm 的结构拒绝（不推进 state）。FFN norm/material 在私有零 MoE 夹具中被动态激活量化吸收，不能数值分离；其真实材料由 formal 逐位对照与既有 FFN oracle 覆盖，该残余覆盖待人工核定。Release、Debug、ASan+UBSan 均 PASS。
- **C++ scalar、合同与完整模型 consumer（待审）**：新增 `include/df/block/ratio1_reuse_block.h`、`src/block/ratio1_reuse_block.{cpp,detail.h}`；Reuse 子层新增私有 metadata/contents/未提交求值/无失败提交接缝，公共入口行为不变。`tests/block/ratio1_reuse_block_contract.cpp` 在小尺寸上以两个已审公共子层的顺序组合为基线，核状态推进、当前 KV、最终残差、next_pre、trace 两接缝，并覆盖短 attention 残差/别名/短 current KV/位置错配/短专家表拒绝且不推进状态；另以有限巨大 FFN 系数触发 Attention 后的 FFN 溢出，核 state/window 不变、原状态同输入重试与干净基线一致。`tests/block/ratio1_reuse_block_consumer.cpp` 以完整模型形状、零 Attention 权重与共享零 FFN 材料调用公共入口，核容量/尾部不写/有限结果/成功路径零分配及 caller MXCSR 保持。CTest 三入口通过：Python 96.66s、contract 0.87s、consumer 5.94s；Reuse 子层既有 scalar 六入口回归通过（23.45s）。**该完整模型数值对照限制已由 2026-11-11 formal 补齐**；边界/错误检出的 C++ 侧补证仍按验收第 4 条推进。

### 提交

- `1e19819` `P0067 block: 建立 layer.21 Reuse 完整 Block 与真实权重闭环候选`（trailer：`Oracle: tests/block/ratio1_reuse_block_contract.cpp`、`Oracle: tests/block/test_ratio1_reuse_block.py`；`check_repo` E=0）。位于 `p0067-ratio1-reuse-block-closure`，未改 VERSION；合入与 patch 递增待最终人工批准。
- `372c4fa` `P0067 block: 补共享主行/hc/norm/材料数值检出与选择拒绝`（`Oracle: tests/block/ratio1_reuse_block_contract.cpp`；`check_repo` E=0）。
- `8b78a48` `P0067 plan: 登记 formal、两接缝、三配置增量与边界补证`（仅 plan/STATUS；`check_repo` E=0）。
- `4fe7a69` `P0067 plan: 登记 MODEL/BUILD 覆盖与复现入口并转知识 updated`（docs/MODEL、docs/BUILD 与 plan/STATUS；`check_repo` E=0）。
- formal 数值证据固定在 `1e19819`；`372c4fa`、`8b78a48` 与 `4fe7a69` 仅测试、知识与登记，无数值、绑定或依赖变化，按验收第 9 条不触发完整重跑。
- 本笔 merge 提交 `Merge P0067: 合入已审 Reuse 完整 Block 与 layer.21 真实闭环并完成生命周期` 按用户授权同步合入、P/STATUS 结项、knowledge/followups 与 VERSION 0.1.66→0.1.67；仅本地合入，不 push/tag。

## 收尾

- 验收或停止依据：completed；用户已确认继续第 3、4 项并在约定交付、证据与披露限制后授权合入。受测 `1e19819` 源码外干净候选 formal 1 步 Release 普通 28,016 项 + trace 两接缝 20,484 项 0 失败，formal_clean=true/dirty=false；Debug/Release/core ASan+UBSan 增量全过。`372c4fa`、`8b78a48` 与 `4fe7a69` 仅测试、知识与登记，无数值、绑定或依赖变化，按身份继承；本地 `--no-ff` 合并提交同步 P/STATUS 结项及 VERSION 0.1.66→0.1.67，不重复长验证。
- 知识处置：updated；新增组合与存储契约归 [RATIO1_REUSE_BLOCK](../docs/RATIO1_REUSE_BLOCK.md)，覆盖/限制归 [MODEL §4](../docs/MODEL.md#4-精确性链条)，复现入口归 [BUILD §7](../docs/BUILD.md#7-测试清单)，理由归 [D0059](decisions/d0059-ratio1-reuse-block-composition.md)；FFN norm/material 私有夹具不可分离的残余限制已在 MODEL §4 披露，原始流保留既有封存，followups=[]。
- 剩余义务：无；followups=[]。范围外方向与未测输入/硬件不自动成为后续承诺；仅本地合入，不推送或打 tag。
