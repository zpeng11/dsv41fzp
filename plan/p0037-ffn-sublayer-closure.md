---
id: P0037
title: 建立单 token FFN 子层的参照、生产 scalar 与真实权重组合闭环
status: completed
created: 2026-10-19
updated: 2026-10-20
knowledge: updated
docs: [docs/FFN.md, docs/MHC.md, docs/MOE.md, docs/MODEL.md, docs/BUILD.md]
bench: []
decisions: [D0011, D0024, D0027, D0028, D0029]
followups: []
---

## 意图

接续已验收的完整 MoE 与 mHC/RMSNorm，将受控 FFN 接线推进为实际计算组件组成的单 token FFN 子层。成功交付是独立组合参照、可调用的生产 scalar 及固定层真实 checkpoint 组合证据，使带归一化和 mHC 残差包装的 MoE 成为可独立消费的半层；不以此宣称完整 Transformer block、真实模型激活、模型质量或性能已经验收。

## 验收

- [x] **前置与组合契约审议**：继承既有组件已通过证据；新增接口、数值域、观测及存储/环境契约唯一见 [FFN](../docs/FFN.md)，取舍见 D0029。契约经用户审议方可编码，不改写上游数值语义，不以本 P 的范围批准替代契约审议。
- [x] **独立组合参照**：交付 FFN §3 的普通与 trace 入口，复用 `ref/mhc.py`、`ref/full_moe.py` 实际结果完成 §2 接线。以独立期望核对系数传递、残差来源和各转换边界，不以被测包装自身重算作真值；参照与新增边界证据经用户审议通过后再实现生产组合。
- [x] **生产入口与同核心观测**：交付 FFN §4 的 `df_core` 入口与公共消费者，仅依赖公共头和生产库；实际复用既有组件，不复制数值核心或构建通用 block 框架。普通/观测共用核心，直接对照上一级组合参照，核对混合系数、pre 折叠、归一化、MoE 输出、post 输出及返回的下一 pre，不重建上游内部完整轨迹。
- [x] **联合预检、存储与资源**：按 FFN §3～§4 验证全参数前置检查、快照/稳定载荷及存储分离，覆盖晚位置非法参数、跨组件非法别名、输入不变、尾部保护、正式结果及观测的成功后提交；运行失败仅允许有效工作区改变。核对成功路径分配保证及生产普通/观测在成功和拒绝下的完整 MXCSR，不混同 Python 保证。
- [x] **组合数值域与错误检出**：依 FFN §2 分开记录外部参数拒绝与中间运行失败，覆盖各 BF16 边界有限域及最终 post 的转换规则。新增用例覆盖非 identity 上游 pre、可区分残差拷贝、正确返回下一 pre、BF16 落点与跨组件失败。错误接线至少覆盖错用当前 pre、错用残差、遗漏/重复残差、错误中间量传递及返回错误 pre；每类有同例正确基线与完成求值后的阶段或输出差异，参数拒绝或执行器故障不充当数值错误检出。
- [x] **固定层真实权重组合**：复用 P0034 的离线读取、只读映射与完整专家表绑定模式，固定 `layers.0`，新增消费 `hc_ffn_fn`、`hc_ffn_base`、`hc_ffn_scale`、`ffn_norm.weight`，与该层真实 Gate、routed 专家表和共享三矩阵共同进入生产子层。按实际存储 dtype 解释新增张量并独立验证字节绑定，不新增格式或生产加载器。输入仍为人工有限 BF16 残差和显式非 identity pre；归一化后的输入实际决定路由，不能沿用旧输入的专家选择或旧 P0034 输出作为新真值。报告保留快照/执行器身份、输入及载荷指纹、读取/映射边界和阶段比较，缺权重或执行器故障非零退出，不 skip。
- [x] **增量复现与成本控制**：仅运行新增组合、读取绑定、公共消费者及实际修改影响的定向回归；在已提交干净检出、源码目录外完成 ENV-A 的 Debug/Release 与既有 core ASan+UBSan 范围内适用增量验证，无 skip、告警或非预期报告，不扩大 sanitizer scope。继承旧组件证据，不复跑旧全量、码点穷举、旧非线性全域证明或无关源码变体门禁，不将 P0034 旧真实验收作为开工前置重跑。新子层真实快照验收仅在合成验证及静态审阅稳定后集中运行一次，同一输入的参照计算供普通/观测及多执行器复用；若发现有效性问题，说明受影响范围后定向补证，不以成本为由跳过新增路径验收。不设性能门槛，运行成本不作引擎性能结论。
- [x] **治理、知识与人工收尾**：实现走本项短命分支；有效 `Oracle:`、严格范围审计、差异格式与修改页引用检查通过。用户分别审议新增契约、组合参照及生产实现/真实权重增量证据，最终人工验收包含知识处置。依 D0011 归档组合契约与操作知识，分别登记参照和生产覆盖，回填 knowledge/followups 并同步 STATUS；范围确认、起草、提交或合并均不替代这些关口。

## 记录

### 范围与依据

- 前置为 [P0031](p0031-full-moe-oracle.md)、[P0032](p0032-full-moe-scalar.md) 的完整 MoE，[P0034](p0034-checkpoint-full-moe.md) 的固定层真实权重组合，以及 [P0035](p0035-mhc-rmsnorm-oracle.md)、[P0036](p0036-mhc-rmsnorm-scalar.md) 的 mHC/RMSNorm。单 token、单进程、CPU ENV-A；模型常量引用 [MODEL](../docs/MODEL.md)，既有数值契约唯一见 [MHC](../docs/MHC.md) 与 [MOE](../docs/MOE.md)，不重做组件验收。
- 官方切分依据为只读镜像 `third_party/reference/inference/model.py:988-994`；测试侧受控编排见 MHC §4。生产基础为 `include/df/core/mhc.h` 与 `include/df/core/full_moe.h`；新增张量清单依据 `tools/ckpt_inventory.py:310-316`，已有读取能力见 `tools/ckpt_full_moe.py`。真实权重仅验证新子层数值路径，真实模型激活与官方 GPU 等价不由人工输入替代。
- 同一 P 内保留契约、组合参照、生产组合与真实权重四个先后阶段。预计新增 `ref/ffn.py`、`include/df/core/ffn.h`、`src/core/ffn.cpp` 及必要私有组合构件、增量测试/执行器和离线工具；文件命名与观测形制在契约审议时明确。仅为联合预检局部复用或提取必要私有机制，不重构通用框架、不改变旧公开入口语义，不因实现不便修改旧 oracle。
- 合成组合保留既有 `image_token`/`bias_vl` 选择能力并定向验证透传；真实 checkpoint 验收沿用固定层文本路径，不扩成真实图像路由或多模态流水线。新工具复用旧读取机制而保持旧工具语义，正式调用仍保留完整外部参数预检，不将继承测试证据理解为跳过运行时检查。
- 范围外：attention、RoPE、KV cache、压缩与索引、完整 block/模型、多层、多 token、batch、embedding/head、Engram、DSpark、多模态流水线、真实模型激活与质量、生产 artifact/加载器、新 pack/量化格式、SIMD/CUDA、融合及性能优化。不承接 P0005、CI 或 bench 工作流；后续方向按需另立 P，不预建移交义务。不改只读镜像、冻结工件或手工修改 VERSION。
- 知识归档：[FFN](../docs/FFN.md) 为新增组合契约的唯一来源，原组件规则只链接 MHC/MOE；[D0029](decisions/d0029-ffn-sublayer-composition.md) 只留半层接口及提交选择理由。交付后 MODEL §4 分别登记参照与生产覆盖，BUILD §7 登记实际运行入口与增量策略，STATUS 仅记状态。契约与知识处置仍经人工审议，不提前登记已有能力。

### 最终证据

- 参照阶段，ENV-A：`e6676b4` 独立干净检出，Debug/Release 各 1/1 CTest、14/14 用例通过；驱动 error/skip/无匹配退出 1/1/2。用户已审议并阶段合入 `cba8e64`。最终证据在 `scratch/p0037-ffn-sublayer/reference/clean/`，原详细记录见 `e326e7a`。
- 生产阶段，ENV-A：实现 `e326e7a97a98189179aef5d415df905364cc9c21` 独立 `--no-local` 检出至 `/tmp/p0037-production-clean-5obg_ztv/repo`，起止 dirty=false、tracked 文件指纹不变。从源码目录外按 BUILD §7 构建四个新增目标，仅运行 FFN scalar、合成 checkpoint 与编译选项增量，Debug/Release/core ASan+UBSan 各 9/9 CTest 通过，无 skip、告警或 sanitizer 报告。旧数值组件、参照和保护工件不变，未复跑旧套件。命令、身份与日志见 `scratch/p0037-ffn-sublayer/production/clean/incremental.json` 及各配置目录。
- 固定真实快照 `2cba9e42aa026125f3ed06c6d98c1db82f7ca027`，同一干净检出、ENV-A：单个人工残差与非 identity pre，完整专家表及新增 hc/norm 字节绑定；归一化后实际选择 `[124,28,86,240,249,95]`。一次 `ref/ffn.py` 计算供 Debug/Release 普通/观测复用，两执行器各 17 个比较条目、107552 项，总计 215104 项通过，全部阶段两侧指纹一致。报告与启动/退出身份在 `clean/real-resume-1/`，report SHA256 `02a9856a555dcfa7df65d0c5b130069e1def40cab0bdb638c5a95ef07d534079`；退出 0，dirty=false、源码及执行器指纹不变。原 `clean/real/` 无完成报告且进程已消失，仅恢复缺失真实阶段，不重跑已过增量；中断原因未确定，恢复说明见 `clean/recovery-notes.md`。
- 独立实现/测试审阅问题已关闭。生产中间边界证明 collapsed/normalized/MoE Inf 拒绝，不外推 NaN 全链可达；最终 Inf 仅由真实 post 独立调用证明。严格实现范围审计 `cba8e64..e326e7a` 为 E=0 W=0 I=0；收尾提交及合并另做严格审计、差异格式与修改页引用核对。

### 评审处置

- 2026-10-19：用户同意单 token FFN 子层参照、生产 scalar 与固定层真实权重组合范围，并授权起草 P；登记 draft，新增契约、组合参照及最终实现保留人工审议。
- 2026-10-19：用户审议同意本 P 的实现方式，授权按仓库流程和 D0011 推进；转 active，建立 `p0037-ffn-sublayer-closure` 分支，形成 D0029 与 FFN 组合契约审议稿，契约批准后进入参照编码。
- 2026-10-19：用户审议同意新增契约与决策改动，授权继续推进提交合入；D0029 转 accepted，前置契约关口通过，进入组合参照实现，参照验收先于生产编码的关口保留。
- 2026-10-19：用户审核同意已交付参照实现、增量证据与知识登记，授权按流程合入；参照关口通过，仅阶段合入 main，P 保持 active，未交付的生产组合与真实权重闭环继续由本项承接。
- 2026-10-19：用户审议通过 P0038 草案并授权进一步推进；依已确认的先后顺序，在 `p0037-ffn-production-closure` 继续本项生产实现与增量验证。
- 2026-10-19：用户审核同意本项实现并授权按流程推进合入；据此提交已审实现与知识登记，完成干净检出及固定真实快照验收后依证据收尾合入，未满足验收条件不得结项。
- 2026-10-20：用户要求继续既有合入流程；仅恢复中断且无完成证据的真实阶段。恢复验收通过，独立证据审阅无阻塞，依原授权与上述证据结项。

### 提交

- `bae33c8`：P0037 转 active，归档已批准的 FFN 契约与 D0029，进入参照实现。
- `e6676b4`：FFN 组合参照、同核心边界观测与增量验证，登记 MODEL/BUILD；携带 `Oracle: tests/core/test_ffn.py`。
- `4c725bc`：归档参照干净复现证据，保留分阶段人工验收关口。
- `820c798` / `cba8e64`：记录参照人工验收与阶段合入，不结项。
- `e326e7a`：生产 FFN、离线工具、定向测试与知识登记；携带 `Oracle: tests/core/test_ffn_scalar.py`。
- 本次收尾提交依用户合入授权及干净/真实证据完成结项，状态与 STATUS 同步；合并提交按流程递增版本。

## 收尾

- 验收或停止依据：用户已人工审议同意实现并授权按流程合入；`e326e7a` 的三配置干净增量与固定真实快照均通过，依授权据证据结项。不宣称真实模型激活、官方 GPU 等价、完整 block 或性能成立。
- 知识处置：updated；组合契约归 [FFN](../docs/FFN.md)，参照/生产/真实权重覆盖归 [MODEL §4](../docs/MODEL.md#4-精确性链条)，运行入口及成本控制归 [BUILD §7](../docs/BUILD.md#7-测试清单)，理由留 D0029；知识登记随已审实现获准合入。
- 剩余义务：无本项遗留义务，followups 为空；[P0038](p0038-attention-projection-closure.md) 为独立后续方向，不接收本项欠账，P0005 与其他范围外工作不变。
