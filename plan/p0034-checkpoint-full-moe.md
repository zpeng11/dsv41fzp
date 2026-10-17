---
id: P0034
title: 建立固定层单 token 完整 MoE 的真实 checkpoint 数值闭环
status: completed
created: 2026-10-17
updated: 2026-10-17
knowledge: updated
docs: [docs/ROUTER.md, docs/MOE.md, docs/EXPERT.md, docs/MODEL.md, docs/BUILD.md]
bench: []
decisions: [D0011, D0012, D0024, D0025, D0026]
followups: []
---

## 意图

接续 [P0032](p0032-full-moe-scalar.md) 的完整 MoE 生产 scalar 与 [P0033](p0033-checkpoint-shared-expert.md) 的真实共享专家三矩阵闭环，将固定层的真实 Gate、实际路由选中的 FP4 专家与 FP8 共享专家接入既有完整 MoE 生产入口。成功交付是从人工 BF16 输入到最终 BF16 输出的真实权重组合链可追溯、可逐边界核对，补齐权重身份、专家索引和两支路合流的连接证据；完整仅指 MoE 子块，不代表完整层、模型质量或性能验收。

## 验收

- [x] **前置与固定范围**：复用已验收的清点、单专家与共享专家真实权重读取、Router 和完整 MoE 参照及生产入口。固定 [MODEL §2](../docs/MODEL.md#2-结构与格式) 的 [ckpt] 快照与 `layers.0.ffn`，仅文本 token、确定性非退化的有限 BF16 人工输入；Gate、专家三矩阵及 scale 均保持完整模型维度，数值与预检契约承接 ROUTER、EXPERT 与 MOE，不修改旧语义。
- [x] **有界读取与独立核对**：读取真实 `gate.weight` 与 `gate.bias`，按实际专家 ID 配对 routed 专家的 W1/W3/W2 及 scale，并复用 P0033 的共享三矩阵读取能力。尺寸期望来自配置与官方构造规则，不由被检头部生成；独立核对张量身份、dtype、shape、数据区基址、区间、字节与载荷指纹。无权重合成用例覆盖非零偏移、首末位置、跨 shard 与可区分专家载荷；不得以两端共用读取结果后的 parity 替代读取验收。
- [x] **完整专家表与文件接线**：提供测试专用、文件支撑的有界权重接线，保留完整真实专家表及既有全表元数据、内容与联合预检，不以内联全部十六进制载荷作为真实规模传输方式。所有描述符引用正确且调用期间稳定的真实载荷，不以合成或别名替身填充未选专家，不先由 Python 选出少量专家后缩减生产表。数值计算只覆盖输入实际选中的专家；报告区分文件映射、预检读取与数值消费范围，未选专家的预检通过不记为数值验收。
- [x] **真实路由与完整生产 parity**：真实 Gate 驱动生产路由，独立核对专家 ID、顺序和权重，并验证按该 ID 消费对应真实三矩阵。普通与观测入口均调用既有 `full_moe` 生产核心，直接对照 `ref/full_moe.py`，路由结果对照既有 Router 参照；逐边界核对 routed 部分和、shared 输出、合流与最终 BF16，比较口径沿用既有契约。不在 Python 拼接生产支路结果，不以前一级 Python 中间量替换生产阶段输入，不只检查最终输出。
- [x] **失败传播与接线错误检出**：新增合成负控覆盖 Gate/专家 ID/矩阵或 scale 错配、读取偏移错误、缺失载荷、越界、短读/截断、非法编码、文件映射与执行器协议故障、阶段结果不符；未选专家的非法材料仍被既有预检拒绝。接线错误有同例正确基线，区分读取/协议拒绝与完成计算后的数值差异；缺权重、超时或失败均非零退出、不 skip，错误定位到用例、张量或阶段，不重做旧生产源码变体门禁。
- [x] **离线证据与增量复现**：提供源码目录外可调用的显式验证入口，报告 ENV-A、快照 revision、源码 SHA/版本/dirty、执行器身份与指纹、输入构造、专家选择、读取/映射范围、载荷指纹、命令和逐阶段结果。新增合成测试不依赖网络或本机权重；已提交干净检出、外置 Debug/Release 完成新增套件及实际修改影响的定向回归，并完成本项真实组合验证；C++ 接线仅在既有 core ASan+UBSan 范围内补适用增量验证。继承已通过旧组件证据，不重跑旧全量、码点穷举、SiLU 全域、旧源码变体或独立专家真实权重验收，不扩大 sanitizer 范围，不设性能门槛；无 skip、告警或非预期报告，严格范围审计、差异格式、引用及适用提交 trailer 检查通过。
- [x] **知识与人工收尾**：用户人工审议实现、证据及知识处置通过；按 D0011 在 MODEL §4 登记真实组合的实际覆盖及未覆盖部分，在 BUILD §7 归档执行入口与文件接线方法，回填 knowledge/followups 并同步 STATUS。既有数值与预检契约保持原处，不复制到计划或新文档；新增独立取舍如需 D，另立审议，不以范围确认或起草替代实现验收。

## 记录

### 范围与依据

- 读取前置为 [P0016](p0016-checkpoint-inventory.md)、[P0022](p0022-expert-scalar.md) 与 P0033；现有固定 FP4 单专家读取能力仅作局部复用，新增按专家 ID 的接线。路由及 routed 生产前置为 [P0024](p0024-router-scalar.md)、[P0026](p0026-routed-branch-scalar.md)，完整参照与生产前置为 [P0031](p0031-full-moe-oracle.md)、P0032。
- 张量布局与模型尺寸引用 [MODEL §2.1](../docs/MODEL.md#21-权重分量格式表)，环境与快照路径引用 [BUILD](../docs/BUILD.md)；路由、专家与组合契约分别引用 [ROUTER](../docs/ROUTER.md)、[EXPERT](../docs/EXPERT.md)、[MOE §7](../docs/MOE.md#7-完整-moe-生产-cpu-scalar)。不重新定义舍入、归约、bias 或失败语义。
- 主要工程增量是 Gate 读取、完整真实专家表装配与测试专用文件接线。现有 `src/core/moe.cpp` 要求专家表长度匹配 Gate 并校验全部专家，`tests/core/full_moe_exec.cpp` 以内联载荷传参；本项优先考虑只读映射，具体机制在实现设计时落实，须满足上述验收，不削弱生产预检。完整表映射与必要预检属于范围内，不扩大为其他层或全专家逐一数值扫描。
- 预计新增离线 checkpoint 验证工具、无权重合成测试与必要 C++ 执行器接线，复用既有读取机件、参照与生产核心；不为复用建立跨工具框架，不修改生产公共契约，不建设通用加载 API、artifact/pack 格式或生产加载器。
- 范围外：图像 token 与 `bias_vl` 路径、其他层扩展、所有专家逐一数值验收、真实模型激活采集、RMSNorm、mHC、attention、Transformer block、完整模型、生成质量、官方 GPU 等价、batch、DSpark、SIMD/CUDA、融合、调度、多卡与性能优化；不承接 P0005、CI 或 bench 工作流。
- 不修改旧 oracle、只读官方镜像、冻结工件、量化格式版本或引擎 VERSION。知识待实际交付后补 MODEL/BUILD；不提前登记已验收入口，不预建范围外后续项或移交义务。

### 最终证据

- ENV-A；实现提交 `a5eefd9c547c6d5440b5b2ca679afcf4ac2a8185`，VERSION 0.1.31。`git clone --no-local --single-branch --branch p0034-checkpoint-full-moe` 至 `/tmp/p0034-clean-20261017-175600-4039682/repo`，起止 dirty=false；工具 `tools/ckpt_full_moe.py`（`6161b065…`）、执行器源码 `tests/core/full_moe_ckpt_exec.cpp`（`6c0ab152…`）、测试与知识页指纹与人工审议候选一致，据此按源指纹继承已审议真实组合证据，不改写其原始身份。最终身份与日志归 `scratch/p0034-checkpoint-full-moe/closure-20261017-175600-4039682/`。
- 已提交干净检出：Debug 与 Release 的 `tools.ckpt_full_moe` 各 20 项、core ASan+UBSan 的 `core.full_moe.ckpt` 20 项，以及两配置 `bb.compile_flags` 与 `core.compile_flags` 均通过，无 skip 或非预期报告；仅执行新增与受影响入口，继承旧组件证据，不重跑旧全量、码点穷举、旧源码变体或独立专家真实权重验收。干净检出 `check_repo.py --audit --range e9eb88e..a5eefd9 --strict` 为 E=0 W=0 I=0，范围差异仅本项工件，提交含有效 `Oracle: tests/tools/test_ckpt_full_moe.py`。
- 正式 CLI 从 `/tmp` 以源码、快照、双配置执行器及报告的绝对路径调用；每个人工输入直接计算一次完整 `ref/full_moe.trace_moe`，两配置普通/观测合计 314,952 项比较通过，退出码 0、stderr 为空。`mixed` 与 `group_ramp` 分别选中不同的专家集合，合计 12 个真实专家参与数值求值。完整命令、快照 revision、输入与载荷指纹见 `final-cli/report.json`；`start.json`/`end.json` 证明工具、执行器源码、双配置二进制与全部 ref 文件运行前后指纹一致。本次墙钟 8,002 秒、运行期进程观察内存约 115 GiB（非精确峰值，无阶段计时），仅作复现成本记录，不是引擎性能结论。
- 报告区分整文件映射 7,389,759,032 字节、绑定及参照唯一载荷 7,258,803,456 字节、两输入所消费的唯一载荷并集 264,965,376 字节与累计读取请求 7,259,874,816 字节。全表预检和参照物化不等于未选专家数值验收。
- 独立脚本以配置构造期望并自解析原始 index/header，核对 2,312 个张量的全部绑定；11,559 项原始结构检查、6,936 项绑定比较与 49,117 项报告集合/区间/完整载荷指纹交叉均通过，见 `final-cli/identity-crosscheck.log`。脚本缺项、ID 错配及指纹篡改等八项负控均拒绝，见 `logs/identity-rehearsal.log`。
- 用户已人工审议通过实现、证据与知识处置并授权提交合入；候选指纹核对、已提交干净检出增量复现与新增提交范围审计补证成立，据此同步结项。

### 评审处置

- 2026-10-17：用户同意固定层、文本单 token 完整 MoE 真实 checkpoint 闭环范围并授权起草 P；登记 draft，包含保留完整专家表预检的测试专用文件接线，尚未启动实现。
- 2026-10-17：用户授权按本项及 D0011 推进决策与编码，登记 active 并建立短命分支；形成 [D0026](decisions/d0026-checkpoint-full-moe.md) 候选，最终决策、实现与知识处置保留人工审议。
- 2026-10-17：独立审阅要求保留完整直接参照，关闭文件接线、未对齐读取、工作区隔离、协议长度/顺序、NaN 比较及证据完整性问题；公共缓存方案删除。最终正式 CLI 与独立读取交叉通过，候选提交人工审议；中间中断与临时脚本失败仅留 scratch 过程记录，不计为通过证据。
- 2026-10-17：用户人工审议通过 D0026、候选实现、增量及双配置真实组合证据与知识处置，授权按流程提交合入并保留运行成本可感知；候选工件指纹核对一致，D0026 转 accepted，待已提交干净检出补证后同步结项。

### 提交

- `a5eefd9`：固定层完整 MoE checkpoint 工具、测试专用只读文件映射执行器、新增验证、D0026、知识归档与运行成本提示；含 `Oracle: tests/tools/test_ckpt_full_moe.py`。
- 本次收尾提交依人工审议与干净检出补证同步结项；版本递增由 `Merge P0034` 合并提交记录。

## 收尾

- 验收或停止依据：七项验收成立；用户人工审议通过并授权提交合入，独立审阅关闭，真实组合证据经源指纹核对继承，`a5eefd9` 的已提交干净检出三配置增量复现与范围审计通过。覆盖边界只见 MODEL §4。
- 知识处置：updated；[MODEL §4](../docs/MODEL.md#4-精确性链条) 与 [BUILD §7](../docs/BUILD.md#7-测试清单) 已分别归档覆盖、操作入口与运行成本提示，ROUTER、EXPERT 与 MOE 的数值及预检契约不变，[D0026](decisions/d0026-checkpoint-full-moe.md) 保留取舍理由；用户已审议，不重复知识正文。
- 剩余义务：无本项阻塞或移交义务，followups 为空；其他层、完整模型、批量与性能等范围外方向按需另立 P，不承接 P0005、CI 或 bench 工作流。
