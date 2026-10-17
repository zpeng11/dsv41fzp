---
id: P0033
title: 建立固定 FP8 共享专家真实三矩阵的有界读取与生产数值闭环
status: completed
created: 2026-10-17
updated: 2026-10-17
knowledge: updated
docs: [docs/EXPERT.md, docs/MODEL.md, docs/BUILD.md]
bench: []
decisions: [D0011, D0012, D0025]
followups: []
---

## 意图

接续 [P0030](p0030-shared-expert-scalar.md) 的 FP8 共享专家生产 scalar 与 [P0032](p0032-full-moe-scalar.md) 的完整 MoE 组合，补齐固定共享专家真实 checkpoint 三矩阵进入生产计算链的证据。成功交付是完整权重与 scale 可被有界、可追溯地读取，以人工 BF16 输入驱动既有生产入口并逐阶段对齐独立参照；读取正确性与数值一致性分别验收，为后续完整 MoE 真实权重闭环消除共享支路的独立缺口。

## 验收

- [x] **前置与固定范围**：复用已验收的 checkpoint 清点、共享专家参照及生产入口；数值与布局承接 [EXPERT §7](../docs/EXPERT.md#7-单-token-fp8-共享专家)，不改变既有契约。仅消费下述固定共享专家完整 W1/W3/W2 及对应 scale，不裁剪矩阵维度，不扫描其他权重载荷。
- [x] **有界读取与独立期望**：基于配置与官方构造规则独立核对张量名称、存储 dtype、shape、字节数及权重/scale 配对，不用被检头部生成尺寸期望。手工可核对的临时合成 checkpoint 覆盖数据区基址、非零张量偏移、首末位置、跨输出行块边界的 scale 复用及非方阵三矩阵；独立期望验证实际读取区间与字节，不由被测读取 helper 生成答案，不套用 FP4 布局。
- [x] **真实三矩阵与逐阶段 parity**：使用确定性、非退化的有限 BF16 人工输入，覆盖正负混合及跨组幅值变化；完整三矩阵通过既有普通与观测生产入口，直接对照 `ref/shared_expert.py`，核对输入量化、双投影、bridge、hidden 量化与最终输出。生产后阶段消费实际前阶段结果，不以 Python 中间量替换；比较口径沿用 EXPERT，不只检查最终输出。独立复核真实读取区间、载荷指纹及三矩阵配对，不能以两端共用读取结果的一致性替代读取验收。
- [x] **失败传播与错误检出**：合成反例覆盖错配、越界、短读/截断、非法编码、执行器与协议故障及结果不符；缺权重或失败均使离线命令非零退出，不 skip。读取错位、scale 错映射、W1/W3 接错及阶段结果篡改有同例正确基线并被检出；区分读取/协议拒绝与完成计算后的数值差异，不重做旧生产源码变体门禁。
- [x] **离线入口与身份**：提供可从源码目录外调用的显式验证命令；报告记录 ENV-A、快照 revision、源码 SHA/版本/dirty、执行器身份与指纹、输入构造、张量及读取区间、载荷指纹、命令和逐阶段结果。失败可定位到用例、张量或计算阶段；普通与观测入口均由生产核心计算，不建立测试侧生产副本。
- [x] **增量复现与治理**：新增合成测试不依赖网络或本机权重；已提交干净检出、源码目录外完成 Debug/Release 新增套件及受实际修改影响的定向回归，并完成固定真实三矩阵的 Debug/Release 验证。涉及 C++ 接线时仅在既有 sanitizer 范围内补适用增量验证，无 skip、告警或非预期报告。继承已通过的旧组件证据，不重跑旧全量、码点穷举、SiLU 全域证明、旧源码变体或旧真实权重验收，不扩大 sanitizer scope，不设性能门槛；严格范围审计、差异格式、修改页引用及适用提交 trailer 检查通过。
- [x] **知识与人工收尾**：用户人工审议实现、证据及知识处置通过；按 D0011 在 MODEL §4 登记实际覆盖，在 BUILD §7 归档运行入口及方法要点，回填 knowledge/followups 并同步 STATUS。不以本次范围确认或起草替代实现验收。

## 记录

### 范围与依据

- 读取前置为 [P0016](p0016-checkpoint-inventory.md) 的清点与独立张量预期，方法参考 [P0018](p0018-checkpoint-expert-consumption.md) 的有界消费及 [P0022](p0022-expert-scalar.md) 的真实三矩阵闭环；数值直接上一级为 [P0029](p0029-shared-expert-oracle.md) 的 `ref/shared_expert.py`，生产使用 P0030 的既有入口。
- 固定真实验收使用 [MODEL §2](../docs/MODEL.md#2-结构与格式) 的 [ckpt] 快照，选择 `layers.0.ffn.shared_experts` 完整 w1/w3/w2 及各自 scale；格式与官方来源见 [MODEL §2.1](../docs/MODEL.md#21-权重分量格式表)，环境与本机快照路径引用 [BUILD](../docs/BUILD.md)。人工输入只验证既有 CPU 契约的真实权重消费，不代表真实模型激活、质量或官方 GPU 等价。
- 预计新增 `tools/ckpt_shared_expert.py`、无权重合成测试与必要执行器接线，复用现有清点、参照及生产核心；不为复用而建立跨工具框架，不新增通用矩阵或生产加载 API。
- 范围外：gate 权重/bias 读取、路由选择与专家表接线、完整 MoE checkpoint 合流、其他层或专家扫描、真实模型激活采集、生产加载器/pack、Transformer block、注意力、batch、DSpark、调度/多卡、SIMD/CUDA、融合及性能优化；不承接 P0005、CI 或 bench 工作流。后续完整 MoE 真实权重闭环按需另立 P，不预建移交义务。
- 不修改旧 oracle、只读官方镜像、冻结工件、量化格式版本或引擎 VERSION。知识仅补 MODEL 的实际覆盖与 BUILD 的可运行入口，不重复 EXPERT 数值契约；新增独立取舍如需 D，另立审议。

### 最终证据

- ENV-A；实现提交 `d2fc5873b2842087866e6fc24bab5702397b8669`，VERSION 0.1.30。`git clone --no-local --single-branch --branch p0033-checkpoint-shared-expert` 至 `/tmp/p0033-clean-r2owms8o/repo`，起止 dirty=false；工具、测试、接线及两页知识指纹与人工审议候选一致。从 `/tmp` 在相邻空目录构建 Debug/Release 的 `df_quant_exec`，仅执行 `ctest --test-dir <build> -R '^tools\.ckpt_shared_expert$' --verbose --output-on-failure --no-tests=error`。最终身份与日志归 `scratch/p0033-checkpoint-shared-expert/closure-r2owms8o/`。
- 固定 [ckpt] 快照完整三矩阵在已审议工作树候选（基于 `b4d6ed0`，dirty=true）中，以 `tools/ckpt_shared_expert.py <snapshot> --exe <debug-exe> --exe <release-exe> --json <report>` 通过双配置执行器，原始命令、报告及指纹在上述证据目录的父目录；提交后核对并继承，不改写其原始身份。人工输入各计算一次参照 trace；ordinary 78,752 项、trace 124,832 项，共 203,584 项比较通过。独立脚本从配置、index 与原始 shard 头推导坐标，复核 19,456 段读取、完整载荷 35,424,000 字节及执行器指纹；114 项报告/读取核对通过，覆盖 9,728 个输出行。独立复核不调用被测读取 helper。
- 真实验证启动后仅补充 `TimeoutExpired` 的导入与异常包装；起始工具源码已留存并核对 SHA，成功数值路径及执行器不变，继承本次真实数值证据，不重复完整权重计算。新增超时负控验证统一失败与用例/入口定位；最终候选的增量套件另行验证。
- 已提交干净检出的两个配置各 23 项通过，无测试 skip 或非预期报告；合成读取期望独立解析原始头部，真实临时执行器负控覆盖退出失败与非法响应，超时负控保留上下文。构建无告警，无 C++ 源码或协议变更，不扩大 sanitizer 范围；旧生产代码、参照与冻结材料未改，继承旧证据。干净检出 `check_repo.py --repo <checkout> --audit --range b4d6ed0..d2fc587 --strict` 为 E=0 W=0 I=0，差异格式与修改页引用检查通过，提交含有效 `Oracle: tests/tools/test_ckpt_shared_expert.py`。
- 用户已人工审议通过决策、实现、证据与知识处置并授权提交合入；候选指纹核对、已提交干净检出增量复现和新增提交范围审计补证成立，据此同步结项。

### 评审处置

- 2026-10-17：用户同意固定 FP8 共享专家真实三矩阵闭环范围并授权起草 P，登记 draft。
- 2026-10-17：用户授权按本项及 D0011 推进决策与编码，登记 active 并建立短命分支；形成 [D0025](decisions/d0025-checkpoint-shared-expert.md) 候选，最终决策、实现与知识处置保留人工审议。

- 2026-10-17：独立审阅发现执行器超时缺少统一错误定位，已修复并补两项负控；读取期望改为独立解析原始头部，补真实坏执行器协议路径。最终静态复核无新增实质问题，候选双配置增量与真实权重验证通过。

- 2026-10-17：用户人工审议通过 D0025、候选实现、增量及真实权重证据与知识处置，授权按流程提交合入；八项候选工件指纹核对一致，D0025 转 accepted，待已提交干净检出补证后同步结项。

### 提交

- `d2fc587`：共享专家 checkpoint 工具、新增验证、D0025 与知识归档；含 `Oracle: tests/tools/test_ckpt_shared_expert.py`。
- 本次收尾提交依人工审议与干净检出补证同步结项；版本递增由 `Merge P0033` 合并提交记录。

## 收尾

- 验收或停止依据：七项验收成立；用户人工审议通过并授权提交合入，独立审阅关闭，真实权重证据经指纹核对继承，`d2fc587` 的已提交干净检出双配置增量复现与范围审计通过。覆盖边界只见 MODEL §4。
- 知识处置：updated；[MODEL §4](../docs/MODEL.md#4-精确性链条) 与 [BUILD §7](../docs/BUILD.md#7-测试清单) 已分别归档覆盖与操作入口，EXPERT §7 数值契约不变，[D0025](decisions/d0025-checkpoint-shared-expert.md) 保留取舍理由；用户已审议，不重复知识正文。
- 剩余义务：无本项阻塞或移交义务，followups 为空；完整 MoE checkpoint 等范围外方向按需另立 P，不承接 P0005、CI 或 bench 工作流。
