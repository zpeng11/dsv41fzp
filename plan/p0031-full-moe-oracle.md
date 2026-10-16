---
id: P0031
title: 建立单 token 主干完整 MoE 的 CPU 规范参照与合流验证
status: completed
created: 2026-10-16
updated: 2026-10-16
knowledge: updated
docs: [docs/MOE.md, docs/ROUTER.md, docs/EXPERT.md, docs/COMPUTE.md, docs/MODEL.md, docs/BUILD.md]
bench: []
decisions: [D0011, D0020, D0022, D0023]
followups: []
---

## 意图

接续 [P0025](p0025-routed-branch-oracle.md)/[P0026](p0026-routed-branch-scalar.md) 与 [P0029](p0029-shared-expert-oracle.md)/[P0030](p0030-shared-expert-scalar.md)，将已分别验收的 routed 与共享专家支路组成单 token 主干完整 MoE，补齐合流及最终输出转换的独立验证。成功交付是从 BF16 输入、经真实路由与两类专家计算到 BF16 输出的 Python 慢参照，为后续完整 MoE 生产实现建立直接上一级；“完整”仅指 MoE 子层，不指 Transformer block 或完整模型。

## 验收

- [x] **开工前契约审议**：[D0023](decisions/d0023-full-moe-reference.md) 经用户审议接受；合流、最终转换、跨支路预检与失败契约见 [MOE §6](../docs/MOE.md#6-单-token-完整-moe-参照)，并经用户审议。承接 [D0020](decisions/d0020-routed-branch-reference.md)、[D0022](decisions/d0022-shared-expert-reference.md) 及上游契约，不改写旧决策，不据官方阶段顺序推定 GPU 逐位等价。
- [x] **完整参照入口**：新增独立组合模块，接受 BF16 原始位输入、既有路由参数、完整 FP4 专家表及 FP8 共享专家三矩阵，返回 D 长 BF16 原始位结果；实际调用既有 routed 与共享专家参照，后阶段消费实际前阶段结果。文本/图像路由选择沿用 ROUTER，旧公开入口与数值语义不变，不以预制支路输出替代完整组合。
- [x] **新增数值边界**：按经审议的 MOE 契约核对 routed FP32 部分和、共享专家输出、合流后的 FP32 值及最终 BF16 值；证明未提前舍入 routed、未在合流处重复施加路由权重、共享支路仅加入一次。上游量化、权重与非线性落点保持不变，不以最终输出一致替代边界核对。
- [x] **同核心观测**：普通与 trace 共用核心；trace 保留上述新增边界并复用必要的既有支路观测，能区分支路、合流及最终转换差异，不新增整矩阵点积轨迹或另一套计算实现。
- [x] **独立期望与真实组合**：新增加法及最终转换由独立精确算术与格点/舍入判定生成期望，不调用被测新增 helper 或参照核心自证；可复用既有测试侧独立期望构件。合成且可区分的两类专家矩阵验证实际路由、编号/权重接线、同一输入进入两支路及共享支路无路由权重；有限值、零及 Inf 按位比较，NaN 沿用既有分类口径，不用 allclose。
- [x] **边界、失败与环境**：覆盖跨支路维度、类型、长度、编码及共享三矩阵晚位置错误；全部提供参数在任一支路数值求值前完整校验并快照，之后只消费快照，调用方输入不变。任一支路运行中拒绝按约定传播，普通/trace 不交付部分结果。定向覆盖抵消、舍入中点、零、次正规、溢出及合法 Inf/NaN 传播；普通与 trace 在 ENV-A 既有浮点控制模式和状态位初值矩阵下验证继承后的环境契约，不将 Python/Decimal 组合提升为完整 MXCSR 不变。
- [x] **错误检出**：提前 BF16 舍入、遗漏或重复加入 shared、错误最终转换等新增组合变体，须有同例独立正确基线及完成调用后的数值差异；异常、参数拒绝、执行器故障不算数值检出。不可控特殊值可在私有合流节点定向补证，但与真实完整组合证据明确区分；验证入口自身错误须非零退出。
- [x] **增量复现与治理**：仅运行本项新增套件、Debug/Release 新 CTest 入口及实际修改影响的定向回归；已提交干净检出、源码目录外复现，无 skip、告警或非预期报告。继承已通过的旧组件证据，不重跑旧全量、码点穷举、SiLU 全域证明、旧源码变体门禁或旧真实权重验收，不扩大 sanitizer scope，不设性能门槛；有效 `Oracle:`、严格范围审计、差异格式与修改页引用检查通过。
- [x] **知识与人工收尾**：用户人工审议实现、证据及知识处置通过；按 D0011 将组合契约、实际覆盖边界与可运行入口分别归档 MOE、MODEL、BUILD，理由留新增 D，回填 knowledge/followups 并同步 STATUS。不以范围确认、起草、提交或合并替代实现验收。

## 记录

### 范围与依据

- 直接数值前置为 P0025 的 `ref/moe.py` routed 参照与 P0029 的 `ref/shared_expert.py`；P0026/P0030 为已验收的生产支路背景，不作为本慢参照的计算依赖。路由与专家契约只见 [ROUTER](../docs/ROUTER.md)、[EXPERT](../docs/EXPERT.md)，既有 routed 停点见 [MOE §2](../docs/MOE.md#2-聚合与精度落点)，环境限 [BUILD §1](../docs/BUILD.md#1-支持环境) ENV-A。
- 官方阶段依据为只读镜像 `third_party/reference/inference/model.py:841–851,875–904`。已审议组合契约唯一归 [MOE §6](../docs/MOE.md#6-单-token-完整-moe-参照)，独立选择理由归 [D0023](decisions/d0023-full-moe-reference.md)，不在 P 重述数值正文。
- 新增独立完整 MoE 参照模块 `ref/full_moe.py`、`tests/core/` 独立组合与敏感性验证及增量 CTest 接线；复用已验收构件，不修改旧 oracle，不复制量化、点积或非线性核心，不为组合建立通用矩阵、归约或执行框架。
- 范围外：生产 C++、工作区/别名/无分配生产保证、真实共享专家三矩阵 checkpoint 闭环、真实模型激活、生产加载器、Transformer block、注意力与残差、batch、DSpark、调度与多卡归约、SIMD/CUDA、融合及性能优化；不承接 P0005、CI 或 bench 工作流。生产合流与真实权重闭环后续分别立项，本项不预建移交义务。
- 不修改只读官方镜像、冻结工件、量化格式版本或引擎 VERSION。依 D0011，契约正文只扩展 MOE；MODEL §4、BUILD §7 及 STATUS 能力入口待实际交付后登记，不提前宣称覆盖或添加未存在的命令。

### 最终证据

- ENV-A；实现提交 `275f1499d4b0bbe99c5125e086143949bb77e92f`，VERSION 0.1.28。`git clone --no-local --single-branch --branch p0031-full-moe-oracle` 至 `/tmp/p0031-clean-q9itle18/repo`，起止 dirty=false；八项实现、测试、接线及契约归档指纹与人工审议候选一致。全部配置与 CTest 从 `/tmp` 执行，外置目录 `/tmp/p0031-clean-q9itle18/{debug,release}`，未构建 C++；最终身份、命令与日志在 `scratch/p0031-full-moe-oracle/closure/`。
- `ctest --test-dir <build> -R '^core\.full_moe(\.sensitivity)?$' --verbose --output-on-failure --no-tests=error`：Debug/Release 新增入口各 2/2，组合套件各 14/14，无 skip、告警或非预期报告。独立期望核对文本/图像真实两支路及新增落点；定向合流边界、双入口快照、全部共享矩阵晚错误与运行拒绝通过。四种舍入 × 四种 FTZ/DAZ × 两种 sticky 初值 × 普通/trace × 成功/参数拒绝/真实 shared hidden 拒绝，共 192 次环境调用，每次恢复后检查控制、已有 sticky 和完整恢复。
- 四类临时源码变体均在文本/图像真实组合中完成普通/trace 并检出正式输出差异，八条记录均为 real-composition，未使用注入回退。文本/图像差异项数分别为：漏 shared 19/3、重复 shared 17/1、routed 提前 BF16 4/2、最终截断 22/18；同例独立基线与源码/模块身份保护通过。特殊值注入仅作边界补证，不冒充真实组合。
- 两种 sanitizer scope 只配置枚举，新增注册均为零；100 项既有 oracle、生产代码、冻结工件与 VERSION 指纹不变。干净检出 `check_repo.py --repo <checkout> --audit --range 6bc5553..275f149 --strict` 为 E=0 W=0 I=0，提交含有效 `Oracle: tests/core/test_full_moe.py`；修改页 180 项本地引用无断链，范围差异格式检查通过。未重跑旧全量、真实权重或性能验收。
- 用户已人工审议实现、证据与知识处置；独立静态审阅及定点修正复核无剩余阻塞，已提交干净检出增量补证成立，按授权同步结项。

### 评审处置

- 2026-10-16：用户同意单 token 主干完整 MoE CPU 规范参照与合流验证范围，授权起草 P；据此登记 draft。
- 2026-10-16：用户审议通过 P0031 设计，授权按仓库流程与 D0011 推进代码实现；登记 active，建立短命分支，形成 D0023/MOE §6 供审改动。
- 2026-10-16：用户审议通过 D0023/MOE §6 设计，授权按流程开始编码；D0023 转 accepted，新增实现及知识处置仍保留人工验收。
- 2026-10-16：独立实现审阅无阻塞；测试审阅发现 trace 快照覆盖和 NaN 比较域缺口，已补双入口快照及合法/非法 NaN 正负控，并修正测试接线与环境采集窗口、删除重复错误模型。定点复核关闭问题，最终同指纹 Debug/Release 增量验证通过。
- 2026-10-16：用户人工审议通过候选实现、增量证据与知识处置，授权按流程提交合入；提交前 10 项候选工件指纹全部一致，100 项既有保护工件不变。已提交干净检出 Debug/Release 增量复现及严格范围审计通过，据此记录 completed 与 knowledge updated，同步 STATUS。

### 提交

- `275f149`：完整 MoE 参照、独立组合与源码敏感性验证、CTest 及 D0011 单一来源归档；携带 `Oracle: tests/core/test_full_moe.py`。
- 本次结项提交归档已提交干净检出最终证据与人工验收，同步 STATUS；版本递增由 `Merge P0031` 合并提交记录。

## 收尾

- 验收或停止依据：九项验收成立，用户已人工审议通过；独立审阅、已提交干净检出增量复现与严格范围审计补证到位，不以提交或合并替代验收，覆盖边界以 MODEL §4 为准。
- 知识处置：updated；[MOE §6](../docs/MOE.md#6-单-token-完整-moe-参照)、[MODEL §4](../docs/MODEL.md#4-精确性链条)、[BUILD §7](../docs/BUILD.md#7-测试清单) 分别归档组合契约、实际覆盖与操作入口，D0023 保留选择理由；用户已审议，按 D0011 不重复规范正文。
- 剩余义务：无本项阻塞或移交义务，followups 为空；完整 MoE 生产实现、真实共享权重闭环等范围外方向另立 P，不重开本项，P0005、CI 与 bench 工作流不由本项承接。
