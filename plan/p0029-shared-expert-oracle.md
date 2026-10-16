---
id: P0029
title: 建立单 token FP8 共享专家的 CPU 规范参照
status: completed
created: 2026-10-16
updated: 2026-10-16
knowledge: updated
docs: [docs/EXPERT.md, docs/COMPUTE.md, docs/ACTQUANT.md, docs/MODEL.md, docs/BUILD.md]
bench: []
decisions: [D0011, D0015, D0021, D0022]
followups: []
---

## 意图

接续 [P0027](p0027-fp8-grouped-dot-oracle.md)/[P0028](p0028-fp8-grouped-dot-scalar.md)，补齐 [P0026](p0026-routed-branch-scalar.md) 之后完整 MoE 尚缺的 FP8 共享专家计算组件。交付从 BF16 输入到 BF16 输出的单 token Python 慢参照及独立组合验证，为后续同契约生产实现建立上一级；不以组件完成宣称完整 MoE 已验收。

## 验收

- [x] **开工前置决策**：[D0022](decisions/d0022-shared-expert-reference.md) 经用户审议接受，组合契约只见 [EXPERT §7](../docs/EXPERT.md#7-单-token-fp8-共享专家)；量化、FP8 点积和非线性分别引用既有契约，不复制或改写旧数值规则，官方阶段与项目 CPU 选择不推定设备等价。
- [x] **单专家参照**：新增普通与 trace 入口共用核心，接受 BF16 原始位输入及 W1/W2/W3，返回 D 长 BF16 原始位结果。内部最小 FP8 矩阵表示与私有逐行构件仅服务本专家；支持正数且为模型分组倍数的 D/H、单组和多组及非方阵三矩阵，不建立通用 linear 或矩阵运算 API。
- [x] **FP8 矩阵组合**：三矩阵消费 E4M3FN 权重和二维块布局的 E8M0 scale，固定模型使用的 32 分组；独立验证输出行 31/32 两侧的 scale 行复用及 W1/W3 与 W2 的不同形状，不照搬 FP4 逐输出行 scale，不引入补齐或 128 分组。
- [x] **完整阶段与观测**：复用既有激活量化、FP8 单输出点积和无权重 SwiGLU 参照；W1/W3 共享第一套实际量化结果，各投影保留 BF16 落点，桥接后第二次量化再供 W2 消费。共享专家完全省略路由权重乘法；trace 保留量化编码/scale、投影、桥接与最终结果等必要边界，不新增整矩阵点积内部轨迹。
- [x] **独立组合期望**：全部新增边界及正式输出对照独立期望链，后阶段消费期望的前阶段结果；可复用既有测试侧独立期望构件，但不调用被测新增 helper 或参照核心生成期望。有限值、零及 Inf 按位比较，NaN 按既有分类口径比较；不以最终输出一致替代阶段核对，不用 allclose。
- [x] **校验、失败与环境**：覆盖类型、形状、长度、编码及三矩阵晚位置错误，完整校验与快照先于计算，调用方输入不变，失败不返回部分结果或 trace。定向覆盖投影 Inf 可被钳位恢复、hidden 非有限在第二次量化边界拒绝及最终 W2 Inf/NaN；普通与 trace 在 ENV-A 既有浮点模式和状态位初值矩阵下验证继承后的环境契约，不把 Decimal 组合宣称为完整 MXCSR 不变。
- [x] **错误检出**：二维 scale 错映射、W1/W3 接错、遗漏或改变 BF16 落点、遗漏第二次量化等组合错误，均有同例独立正确基线及完成调用后的数值差异；观测能定位新增边界，异常、参数拒绝或执行器故障不算数值检出。
- [x] **增量复现与治理**：仅运行本项新增标准库套件及 Debug/Release 新 CTest 入口；已提交干净检出、源码目录外复现，无 skip，缺依赖、错误与异常非零退出。继承旧组件已通过证据，不重跑其全量套件、合法码点穷举或既有源码变体门禁，不扩大 sanitizer scope，不设性能门槛；严格范围审计、差异格式与本地引用检查通过。
- [x] **知识与人工收尾**：实现、证据和知识处置经用户人工审议通过；按 D0011 单一来源归档契约、覆盖边界与操作入口，回填知识及剩余义务并同步 STATUS。不以提交、合并或本次起草授权替代实现验收。

## 记录

### 范围与依据

- 上游为 [P0014](p0014-act-quant-oracle.md)、[P0020](p0020-expert-oracle.md) 与 P0027 的既有参照；P0028 的生产点积不是本项硬依赖。结构参考 `ref/expert.py` 的私有逐行组合，新增 `ref/shared_expert.py`、独立组合套件及敏感性入口，不修改旧 oracle。
- 官方来源为只读镜像 `model.py:27–30,181–205,225–233,830–851,886–904`、`kernel.py:227–270,277–307`；格式和分组依据见 [MODEL §2.1](../docs/MODEL.md#21-权重分量格式表)，FP8 点积只见 [COMPUTE §8](../docs/COMPUTE.md#8-fp8-块缩放单输出点积)，无权重桥接沿用 EXPERT，routed 停点见 [MOE §2](../docs/MOE.md#2-聚合与精度落点)。环境限 [BUILD §1](../docs/BUILD.md#1-支持环境) ENV-A。
- 范围外：生产 C++、routed/shared 合流及最终 MoE 转换、通用 FP8 linear API、注意力投影、真实 checkpoint/模型激活、生产加载器、batch、SIMD/CUDA、融合及性能论断；不承接 P0005、CI 或 bench 工作流。以上方向后续另立 P，本项不预建移交义务。
- 开工前置 [D0022](decisions/d0022-shared-expert-reference.md) 已获用户审议接受，组合契约只见 [EXPERT §7](../docs/EXPERT.md#7-单-token-fp8-共享专家)。量化与点积仍引用 ACTQUANT/COMPUTE；MODEL §4 只登记实际交付的覆盖边界，BUILD §7 只登记可运行入口，不提前写入能力或命令。

### 最终证据

- ENV-A；实现提交 `465e95a7a63c359282fa7879c77910a830320b24`，VERSION 0.1.26。`git clone --no-local --single-branch --branch p0029-shared-expert-oracle` 至 `/tmp/p0029-clean-krqsfn4m/repo`，起止 dirty=false，参照/测试/接线及三页知识指纹与提交一致，全部命令从 `/tmp` 执行。
- 同一干净检出独立脚本 25/25，外置 Debug/Release 新增两项 CTest 各 2/2，内部各 25/25，无 skip；无需 C++ build。独立期望覆盖三矩阵边界与实际量化组合；四种舍入 × 四种 FTZ/DAZ × 两种 sticky 初值 × 普通/trace × 成功/输入拒绝/hidden 拒绝，共 192 次环境调用，控制不变且已有 sticky 不清除。
- 四个临时源码变体均完成普通/trace，正式输出各 64 项不同；首项 BF16 正确→错误：scale 错行 `3f03→3e45`，W1/W3 接错 `3f03→3f99`，投影截断 `3f03→3f09`，漏第二量化 `3f03→3f66`。原源码指纹与模块身份不变。
- Debug/Release 注册新增两入口；quant/core sanitizer scope 均未新增。干净检出 `check_repo.py --audit --range 05eb3f7..465e95a --strict` 为 E=0 W=0 I=0，本地引用 broken=0，差异格式检查通过；最终日志与身份在 `scratch/p0029-shared-expert-oracle/closure/`，不重跑旧全量。

### 评审处置

- 2026-10-16：用户同意研究建议并授权起草 P；据此登记 draft，交付范围为单 token FP8 共享专家 CPU 参照。
- 2026-10-16：用户审议同意 P 并授权按仓库流程与 D0011 推进实现，登记 active、建立短命分支。
- 2026-10-16：用户审议同意 D0022/EXPERT §7 改动，授权继续推进提交合入；D0022 转 accepted，启动参照和增量验证，新增实现仍保留人工验收。
- 2026-10-16：参照静态审阅无阻塞；测试 NaN 比较域、三矩阵晚错误预检哨兵与快照独占消费证据已修正，定点复核关闭；新增两配置验证通过。
- 2026-10-16：用户审议通过已合入的新增实现、最终证据及知识处置，授权继续提交；继承已提交干净检出证据，记录 completed 与 knowledge updated，同步 STATUS，不重跑测试。

### 提交

- `465e95a`：参照、独立组合与敏感性验证、CTest 及单一来源归档，携带 `Oracle: tests/quant/test_shared_expert.py`。
- `1e65c83`：归档已提交干净检出最终证据，同步 STATUS，保留当时待人工验收状态。
- `5eed31d`：`Merge P0029` 非快进合入，版本按合并流程递增至 0.1.27；本次文档结项提交记录后续人工验收并同步 STATUS，不重复合入或递增版本。

## 收尾

- 验收或停止依据：九项验收成立；实现、独立审阅及已提交干净检出增量证据到位，用户人工审议通过新增实现、证据及知识处置。合入先于人工结项，不以提交或合入替代验收，覆盖边界以 MODEL §4 为准。
- 知识处置：updated；[EXPERT §7](../docs/EXPERT.md#7-单-token-fp8-共享专家) 归档共享专家组合契约，[MODEL §4](../docs/MODEL.md#4-精确性链条) 与 [BUILD §7](../docs/BUILD.md#7-测试清单) 分别归档覆盖与操作入口，理由留 D0022；用户已审议，按 D0011 不重复数值正文。
- 剩余义务：无本项阻塞或移交义务，followups 为空；同契约生产实现、完整 MoE 与真实权重闭环另立 P，P0005 阻塞不解除。
