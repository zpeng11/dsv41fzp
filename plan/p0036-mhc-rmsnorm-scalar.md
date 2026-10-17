---
id: P0036
title: 建立单 token mHC 与 RMSNorm 的同契约 C++ 生产 scalar
status: completed
created: 2026-10-17
updated: 2026-10-18
knowledge: updated
docs: [docs/MHC.md, docs/MODEL.md, docs/BUILD.md]
bench: []
decisions: [D0011, D0027, D0028]
followups: []
---

## 意图

接续 [P0035](p0035-mhc-rmsnorm-oracle.md)，将已验收的 mHC/RMSNorm 慢参照落为可独立消费的 C++ 生产组件，闭合参照到生产 scalar 的验证链，并以最小受控接线验证生产入口的组合使用。成功交付是基础运算、阶段观测和存储/失败行为有据可验，为后续真实子层装配提供生产基础；不以此宣称真实层已经跑通或性能提升。

## 验收

- [x] **前置与生产契约审议**：继承 P0035 已验收证据及 [MHC §1～§5](../docs/MHC.md) 数值契约。开工前明确 C++ 参数与快照、工作区、别名、观测缓冲、分配与资源边界、错误映射及输出提交规则，生产契约归档 MHC 并经用户审议；涉及新增独立取舍时另立 D，不改写既有决策或放宽数值语义。
- [x] **完整生产入口**：在 `df_core` 交付 `rms_norm`、`hc_mixes`、`hc_split_sinkhorn`、`hc_pre`、`hc_post` 及所需参数描述，公共消费者仅依赖公共头和生产库，以原始位编码输入输出。后阶段消费实际前阶段结果，不依赖 Python、测试期望或预制中间量；仅局部复用既有生产编码及精确算术，不复制量化格式或重构通用框架。
- [x] **同核心观测与逐阶段 parity**：普通与 trace 观测共用核心，直接对照上一级 `ref/mhc.py` 的普通及 trace 入口，核对 MHC §4 所列阶段与最终编码，不用最终输出一致替代阶段核对，不以 allclose 或生产自身副本作为真值。
- [x] **非线性与数值边界**：按 MHC §2、§5 验证正确舍入的 rsqrt、exp、sigmoid，认证失败显式报告，不退回经验容差或宿主近似。继承已验收独立期望构件，增量覆盖舍入中点、抵消、零、次正规、非线性饱和、逐步非有限拒绝及最终 BF16 转换；不重建或重跑旧参照全域证明。
- [x] **生产存储、失败与环境**：按审议后的生产契约验证完整预检与快照、晚位置非法参数、长度/地址范围、合法及非法别名、输入不变、工作区与正式输出/观测的提交边界；成功与失败均核对存储变化而非仅捕获异常。验证公共消费及约定的分配/资源行为，并在 ENV-A 的约定舍入、FTZ/DAZ 与状态位初值下核对普通/观测的成功和失败路径，不混同 Python 与 C++ 的环境保证。
- [x] **最小受控 Single-Pass 接线**：仅在测试侧用实际 C++ 基础入口复排 MHC §4 编排，以可区分残差、两组参数和受控子层覆盖初始及跨层系数传递。受控子层检查实际 pre/RMSNorm 输出，返回结果由实际 post 消费；对照独立期望核对残差快照、上游 pre 系数与混合方向，不新增公开 block API，不接真实 attention/MoE。
- [x] **错误检出与验证入口**：针对新增生产实现，至少证明错误归约轴或投影落点、comb 转置、Sinkhorn 顺序/epsilon 错误、额外非线性舍入、提前 BF16 舍入、错用当前 pre 及遗漏/重复残差可被检出。每类有同例正确基线与完成计算后的阶段或输出差异，区分基础运算与接线反例；参数拒绝、异常或执行器故障不计作数值检出，验证入口自身故障须非零退出。
- [x] **增量复现与治理**：仅运行本项新增套件、公共消费者及实际修改影响的定向回归；已提交干净检出、源码目录外完成 Debug/Release 与既有 core ASan+UBSan 范围内的适用增量验证，无 skip、告警或非预期报告。继承旧组件已通过证据，不复跑旧全量、码点穷举、旧非线性全域证明、旧源码变体门禁或 P0034 真实权重验收，不扩大 sanitizer scope、不设性能门槛；有效 `Oracle:`、严格范围审计、差异格式与修改页引用检查通过。
- [x] **知识与人工收尾**：用户人工审议实现、增量证据及知识处置通过；依 D0011 将生产契约、实际覆盖与可运行入口分别归档 MHC、MODEL、BUILD，回填 knowledge/followups 并同步 STATUS。不以范围确认、起草、提交或合并替代契约审议与实现验收。

## 记录

### 范围与依据

- 直接上一级为 P0035 的 `ref/mhc.py`；数值与接线契约唯一见 [MHC](../docs/MHC.md)，选择理由见 [D0027](decisions/d0027-mhc-rmsnorm-reference.md)，环境限 [BUILD §1](../docs/BUILD.md#1-支持环境) ENV-A。P0034 的真实完整 MoE 闭环仅作能力背景，不是本项计算或复测依赖。
- 预计新增 `include/df/core/mhc.h`、`src/core/mhc.cpp` 及必要私有数值构件，接入 `df_core`、测试执行器、公共消费者与增量 CTest；观测入口的公开/私有形制在生产契约审议时明确。受控接线是测试交付物，不扩为生产子层或 block 执行框架。
- 范围外：真实 hc/norm checkpoint 与模型激活、加载器扩展、实际 attention/MoE 集成、完整层/模型、Engram、embedding/head、KV cache、RoPE、压缩与索引、batch、DSpark、多模态、SIMD/CUDA、融合及性能优化；不承接 P0005、CI 或 bench 工作流。真实权重与真实子层组合后续按需另立 P，不预建移交义务。
- 不修改旧 oracle、只读官方镜像、冻结工件、量化格式版本或引擎 VERSION。依 [D0011](decisions/d0011-doc-single-source.md)，契约正文只补 MHC 的生产部分；MODEL §4、BUILD §7 与 STATUS 能力入口待实际交付后登记，不提前宣称覆盖或增加未存在的命令。

### 最终证据

- ENV-A；实现提交 `a842e99cced4c0f67e76f65036f805d01ff3328f`，VERSION 0.1.33。以 `git clone --no-local --single-branch --branch p0036-mhc-rmsnorm-scalar` 独立检出至 `/tmp/p0036-clean-cg_onbnn/repo`，起止 dirty=false，候选代码指纹及 275 项既有保护文件一致。从源码目录外配置同级 `debug/release/asan-core`，构建三个新增执行器/消费者；以 `ctest --test-dir <build> -R '^(core\.mhc\.scalar\.|core\.compile_flags$)' --verbose --output-on-failure --no-tests=error` 运行三配置，各 9/9 CTest、30/30 Python 用例，公共消费、存储及环境 C++ 套件通过，无 skip、告警或 sanitizer 报告。身份、命令日志、指纹和最终汇总在 `scratch/p0036-mhc-rmsnorm-scalar/closure/`。
- 五个普通/观测入口逐阶段对照 `ref/mhc.py` 与独立期望，受控接线消费实际生产结果。独立实现、数学和测试审阅问题已关闭，响应准确基数、实际别名及外置输入全存储快照、正式完整 span/工作区尾部、执行器配置来源均补证。四种舍入 × 四种 FTZ/DAZ × 两种 sticky 初值覆盖普通/观测成功、参数拒绝、运行非有限及认证耗尽；不宣称穷举别名、所有输入的环境笛卡尔积或内部定宽 `overflow_error` 的运行触发。
- 干净 Release 检出的 `mhc_scalar_sensitivity.py --build-dir <release> --report <report>` 使用实际编译器与各 TU 编译选项，正确基线先通过，7/7 新域源码变体在完成求值后产生阶段差异：统计轴、投影顺序、comb 转置、Sinkhorn 顺序/epsilon、额外 rsqrt 舍入、提前 BF16。测试侧错误接线另列，不以异常或执行故障计数；报告归 `closure/release/source-mutations.json`。认证依据唯一归 MHC §6.4，不宣称不可达 rsqrt tie 覆盖或将已舍入端点当作实数区间。
- 干净检出 `check_repo.py --repo <checkout> --audit --range 5b9e965..a842e99 --strict` 为 E=0 W=0 I=0，提交携带有效 `Oracle: tests/core/test_mhc_scalar.py`。修改页本地引用、差异格式与保护指纹通过；未改旧 oracle、生产数值文件、冻结工件或 VERSION，未跑旧全量、旧真实权重或性能验收。用户已人工审议同意本轮实现与知识处置并授权提交合入，提交后干净检出补证成立，据此同步结项。

### 评审处置

- 2026-10-17：用户同意单 token mHC/RMSNorm 同契约 C++ 生产 scalar 与测试侧最小受控接线范围，授权起草 P；登记 draft，开工前生产契约及最终实现保留人工审议。
- 2026-10-17：计划审议未发现阻塞；用户授权依据 P0036 与 D0011 推进，转 active 并建立短命分支，形成 [D0028](decisions/d0028-mhc-rmsnorm-scalar.md) 与 [MHC §6](../docs/MHC.md#6-生产-c-scalar) 供审稿，契约审议通过前不编码。

- 2026-10-17：用户审议通过 D0028 与 MHC §6，授权开始编码；前置契约关口通过，进入生产实现和增量验证，最终人工验收保留。

- 2026-10-18：用户人工审议同意本轮实现并授权按流程提交合入；候选代码与保护工件指纹核对一致，开始实现提交及已提交干净检出增量补证。

### 提交

- `a842e99`：mHC/RMSNorm 生产 scalar、同核心观测、整数认证、增量验证与单一来源归档；携带 `Oracle: tests/core/test_mhc_scalar.py`。
- 本次结项提交归档人工验收与已提交干净检出最终证据，同步 STATUS；版本递增由 `Merge P0036` 合并提交记录。

## 收尾

- 验收或停止依据：九项验收成立；用户人工审议同意实现及知识处置，独立审阅问题关闭，已提交干净检出三配置增量复现与严格范围审计通过。覆盖边界以 MODEL §4 为准，不以提交或合并代替验收。
- 知识处置：updated；[MHC §6](../docs/MHC.md#6-生产-c-scalar) 归档生产契约及认证依据，[MODEL §4](../docs/MODEL.md#4-精确性链条)、[BUILD §7](../docs/BUILD.md#7-测试清单) 分别登记覆盖与运行入口，[D0028](decisions/d0028-mhc-rmsnorm-scalar.md) 只留取舍；依 D0011 单一来源，经用户审议。
- 剩余义务：无本项阻塞或移交义务，followups 为空；真实权重、实际 attention/MoE 与完整层集成另立 P，P0005、CI 与 bench 工作流不由本项承接。
