---
id: P0035
title: 建立单 token mHC 残差混合与 RMSNorm 的 CPU 规范参照及子层接线验证
status: completed
created: 2026-10-17
updated: 2026-10-17
knowledge: updated
docs: [docs/MHC.md, docs/MODEL.md, docs/BUILD.md]
bench: []
decisions: [D0011, D0027]
followups: []
---

## 意图

接续 [P0034](p0034-checkpoint-full-moe.md) 已验收的完整 MoE 子块，向非 MoE 主干补齐归一化、残差混合及跨子层系数传递的可信慢参照，为后续同契约生产实现与层装配建立上一级。交付单 token Python CPU 参照及受控子层 Single-Pass 接线验证，不以包装层通过宣称真实 attention 或完整模型已可运行。

## 验收

- [x] **开工前契约审议**：[D0027](decisions/d0027-mhc-rmsnorm-reference.md) 与 [MHC §1～§5](../docs/MHC.md) 经用户审议后再实现；CPU 选择、输入域、精度落点、失败和环境边界明确，不推定官方 GPU 逐位等价。
- [x] **完整基础参照**：`ref/mhc.py` 满足 MHC §1～§3，前阶段实际结果进入后阶段；覆盖 RMSNorm、投影/统计、拆分/Sinkhorn、pre/post，不扩为通用张量框架。
- [x] **同核心观测**：普通/trace 共用数值核心，MHC §4 所列阶段均可核对，不默认记录完整点积轨迹或另建 trace 算法。
- [x] **独立期望**：按 MHC §2、§5，以独立精确算术、格点或认证区间核对每个数值落点；期望链后阶段只消费期望前阶段，不调用被测新增 helper，不以 Torch/NumPy/libm 作真值，不以 allclose 代替编码判定，认证失败显式报错。
- [x] **Single-Pass 接线**：按 MHC §4，用可区分合成残差、两组参数及受控子层覆盖初始系数与跨层传递。受控子层实际检查 pre/RMSNorm 输出，返回可识别结果供 post 消费；核对残差快照、混合方向及输出，不以预制中间量绕过待验运算。编排限测试侧，不新增真实 attention/MoE 集成入口。
- [x] **边界与失败**：定向覆盖零流、非均匀流、抵消、次正规、溢出、舍入中点、非对称混合矩阵与非线性饱和；按 MHC §5 核对有限输入域、Inf/NaN 拒绝、合法零/次正规和最终转换。验证参数晚位置错误先于计算、快照后只消费快照、输入不变、普通/trace 一致、失败不交付部分结果，以及 ENV-A 约定的环境保证。
- [x] **错误检出**：至少覆盖错误归约轴、混合矩阵转置、错误 epsilon 落点、Sinkhorn 初始化/迭代顺序错误、提前 BF16 舍入、错用当前而非上游 `pre_mix`、遗漏或重复残差。每类有同例独立正确基线及完成计算后的阶段或输出差异；参数拒绝、异常或执行器故障不算数值检出，阶段与完整包装反例分别标记。
- [x] **增量复现与治理**：仅运行本项新增套件、Debug/Release 新 CTest 及实际修改影响的定向回归；已提交干净检出、源码目录外复现，无 skip、告警或非预期报告。继承旧组件证据，不复跑旧全量、码点穷举、旧非线性全域证明或 P0034 真实权重验收，不扩大 sanitizer scope、不设性能门槛；严格检查、范围审计、差异格式与修改页引用检查通过，相关提交携带有效 `Oracle:`。
- [x] **知识与人工收尾**：用户人工审议实现、增量证据及知识处置通过；依 D0011 回填归档、knowledge/followups 与 STATUS。不以范围确认、草案或提交代替契约审议和实现验收。

## 记录

### 范围与依据

- P0034 是能力背景，不是数值计算依赖；复用既有编码和精确算术，不改写旧 oracle 的数值语义。官方来源与数值契约只见 [MHC](../docs/MHC.md)，模型参数只见 [MODEL](../docs/MODEL.md)，环境限 [BUILD §1](../docs/BUILD.md#1-支持环境) ENV-A。
- 交付独立 `ref/mhc.py`、`tests/core/` 数值与受控接线验证及增量 CTest 接线；先建立慢参照，不承担生产接口、工作区或性能调优。
- 范围外：C++ scalar、真实 checkpoint/模型激活、实际 attention/MoE 包装组合、完整层/模型、Engram、embedding/head、KV cache、RoPE、压缩与索引、batch、DSpark、多模态、SIMD/CUDA、融合与性能优化、生产加载器和通用张量框架；不承接 P0005、CI 或 bench 工作流。
- 不修改只读官方镜像、冻结工件、量化格式版本或 VERSION。vLLM 仅在具体疑点出现时临时参考，使用时记录固定 revision 与路径，不纳入构建或作为独立期望；本轮无需外部参考。
- 知识分工：MHC 唯一契约正文，D0027 只留选择理由；实际交付后 MODEL §4 登记覆盖、BUILD §7 登记入口，STATUS 记录状态。生产 scalar 与真实权重另立项，不预建移交义务。

### 最终证据

- ENV-A；实现提交 `8d2127722ad3150ce81fa84baa5d0ff843537fdd`，VERSION 0.1.32。以 `git clone --no-local --single-branch --branch p0035-mhc-rmsnorm-oracle` 检出至 `/tmp/p0035-clean-8mgm2t4y/repo`，起止 dirty=false，代码及既有保护工件指纹与人工验收候选一致。从源码目录外配置同级 `debug/release`，未构建 C++；两配置执行 `ctest --test-dir <build> -R '^core\.mhc(\.wiring)?$' --verbose --output-on-failure --no-tests=error`，均为 CTest 2/2，数值/契约 42/42、接线 4/4，无 skip、告警或非预期报告。身份、命令日志与指纹在 `scratch/p0035-mhc-rmsnorm-oracle/closure/` 及其父目录。
- 独立期望逐阶段核对，真实普通/trace 同例抵消、非对称混合、初始与跨层接线通过；错误链为显式期望/包装变体，不冒充参照源码注错。构造与入口重复预检、全部十入口可变输入不变及计算开始后外部变异快照注入通过；认证预算耗尽在公开链传播 `ArithmeticError`，注入撤销后同例独立基线不变。溢出拒绝核对具体算术阶段，不以预检异常代替运行拒绝。
- 四种舍入 × 四种 FTZ/DAZ × 两种 sticky 初值覆盖普通/trace 成功与拒绝，含 RMSNorm、split、pre/post 的实际非零次正规落点；Decimal 当前 context 身份及配置/flags 保持，并有泄漏检出负控。rsqrt 中点规则以独立精确有理数判定补证，不宣称不可达 FP32 中点的端到端样本。
- 独立实现审阅和测试审阅的问题已定点修复并复核关闭；最终同指纹新增套件通过。两个 sanitizer scope 仅配置枚举，均未注册新增入口；103 项既有参照、生产代码、冻结工件及 VERSION 指纹不变。严格仓库审计 E=0 W=0 I=0，差异格式及修改页引用检查通过；未跑旧全量、旧真实权重或性能验收。
- 干净检出 `check_repo.py --repo <checkout> --audit --range e15f71f..8d21277 --strict` 为 E=0 W=0 I=0，提交含有效 `Oracle: tests/core/test_mhc.py`。用户已人工审议实现及知识处置并授权提交合入；已提交干净检出增量补证成立，据此同步结项。

### 评审处置

- 2026-10-17：用户确认范围并授权起草，登记 draft；保留开工前契约及最终实现的人工审议。
- 2026-10-17：用户要求按 P0035 与文档防膨胀原则推进 D 和编码；转 active，建立短命分支，形成 D0027/MHC 供审草案，契约审议通过前不编码。
- 2026-10-17：用户审阅供审阶段交付后指示继续，D0027 转 accepted，开工前契约关口通过，开始参照与独立测试实现；保留最终人工验收。
- 2026-10-17：用户人工审议同意本轮实现与知识处置，授权按流程提交合入；候选代码及既有保护工件指纹核对一致，开始提交后干净检出增量补证。

### 提交

- `8d21277`：mHC/RMSNorm 参照、独立数值/接线验证、CTest 接线与 D0011 单一来源归档；携带 `Oracle: tests/core/test_mhc.py`。
- 本次结项提交归档人工验收与已提交干净检出最终证据，同步 STATUS；版本递增由 `Merge P0035` 合并提交记录。

## 收尾

- 验收或停止依据：九项验收成立；用户人工审议实现、证据及知识处置通过，独立审阅问题关闭，已提交干净检出增量复现与严格范围审计通过。覆盖边界以 MODEL §4 为准，不以提交或合并替代验收。
- 知识处置：updated；[MHC](../docs/MHC.md)、[MODEL §4](../docs/MODEL.md#4-精确性链条)、[BUILD §7](../docs/BUILD.md#7-测试清单) 分别归档契约、实际覆盖与操作入口，[D0027](decisions/d0027-mhc-rmsnorm-reference.md) 保留选择理由；依 D0011 单一来源，经用户审议。
- 剩余义务：无本项阻塞或移交义务，followups 为空；生产 scalar、真实权重与实际子层集成另立 P，不重开本项，P0005、CI 与 bench 工作流不由本项承接。
