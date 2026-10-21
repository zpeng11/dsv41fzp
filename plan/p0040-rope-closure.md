---
id: P0040
title: 建立单 token 模型固定双配置 RoPE 的频率生成、正逆参照与生产 scalar 闭环
status: active
created: 2026-10-21
updated: 2026-10-21
knowledge: pending
docs: [docs/ROPE.md, docs/MODEL.md, docs/BUILD.md, docs/ATTENTION_PROJECTION.md, docs/QUANT.md]
bench: []
decisions: [D0011, D0030, D0031, D0032]
followups: []
---

## 意图

接续已结项的 P0038/P0039，补齐单 token、无状态的模型位置旋转能力：从显式位置与模型固定频率配置生成旋转因子，完成 Q/共享 KV 的正向 RoPE 及 attention 输出的逆向 RoPE。基础与 YaRN 两种配置共用旋转核心，在同一 P 内完成契约、独立参照与生产 scalar；不止于外部给定频率的旋转 helper，也不以此宣称前后投影已端到端连通。

## 验收

- [x] **前置与契约审议**：继承 P0038/P0039 及所需基础组件的已通过证据，不重跑前置验收。[ROPE §1～§4](../docs/ROPE.md#1-固定配置与布局) 定义固定配置/位置域、频率与三角函数、旋转舍入及输入/中间有限域；契约与 [D0032](decisions/d0032-rope-numerics.md) 经用户审议后编码，不以范围批准代替契约批准。
- [x] **独立频率与旋转参照**：交付基础与 YaRN 两种配置的 `position → frequency → rotation` 普通/trace 参照，共用相邻复数对的正向/共轭逆向语义。频率、三角值、实际乘加及最终 BF16 均有独立期望或认证依据；若采用固定基频或分界表，须从独立公式核验，不能以拷贝生产常量或调用被测 helper 作为真值。频率与旋转可分阶段验证，参照及边界证据经用户审议后再实现生产。
- [x] **模型公共能力与同核心观测**：交付单 token、单进程完整模型布局的生产 scalar 与公共消费者，覆盖完整 Q、共享 KV 的正向及完整 attention 输出的逆向旋转，仅旋转模型指定尾部，其余通道保持原始位。公共调用从位置及固定配置求值，不要求调用方提供 sin/cos；小尺寸或显式旋转因子入口仅作内部验证用途，不扩成任意模型接口。普通/观测共核心，直接对照上一级参照，记录约定的实际频率、相位与旋转结果，不重放旧投影轨迹。
- [x] **数值、布局与接线检出**：两种配置覆盖位置起点、非零位置、长位置及合法上界，YaRN 频段边界、全部复数对、各 head 与共享 KV，验证未旋转区不变及 BF16 落点。错位置/配置、错相邻配对、错尾部或跨 head 串线、正逆符号颠倒、遗漏写回舍入等错误，须在同例正确基线下完成错误求值并产生阶段或输出差异；拒绝或执行器故障不计作数值检出。正向后逆向近似还原仅作辅助性质，不能代替逐阶段独立验证，不要求两次 BF16 舍入后精确还原。
- [x] **存储、失败与环境**：按已审契约验证位置/配置拒绝、尺寸与字节计数、别名、输入与未使用尾部保护、工作区及结果/观测提交语义；方向由固定正逆入口约束，并由前项误接线检出承接，不为拒绝用例新增方向参数。分别覆盖外部非法输入和中间数值域失败。消费前投影结果时不得把上游成功等同于有限输入。新增成功/失败路径核对完整 MXCSR 与适用的舍入/下溢环境保证，不从已有算术组件外推新组合保证。
- [ ] **增量复现与证据成本**：只运行新增频率/旋转参照、生产、公共消费及实际修改影响的定向回归；在已提交干净检出、源码外完成 ENV-A 的 Debug/Release 与既有 sanitizer 范围内适用增量，无 skip、告警或非预期报告。用可复现 BF16 输入核对完整模型布局和约定数值边界；新增证明方法与位置覆盖范围明确，不重跑旧全量、旧数值全域证明或 P0038/P0039 真实权重验收。RoPE 无可学习权重，不人为增加 checkpoint 绑定闭环，不称为真实 attention 激活、官方 GPU parity 或性能证据。
- [ ] **治理、知识与人工收尾**：实现走本项短命分支，计算提交携带有效 `Oracle:`；完成严格范围审计、差异格式及修改页引用核对。契约、参照、生产及最终知识处置分别人工审议；依 D0011 归档唯一数值契约与决策理由，交付后分别登记参照/生产覆盖与运行入口，回填 knowledge/followups 并同步 STATUS。阶段合入不替代结项。

## 记录

### 范围与依据

- 前置 [P0038](p0038-attention-projection-closure.md) 与 [P0039](p0039-attention-output-projection-closure.md) 均已结项，本项不接收其遗留义务。前后边界见 [ATTENTION_PROJECTION §1～§2](../docs/ATTENTION_PROJECTION.md#1-输入与输出) 与 [§6](../docs/ATTENTION_PROJECTION.md#6-输出投影输入分组与输出)；既有量化/转换规则见 [QUANT](../docs/QUANT.md)，验证链与环境分别引用 [MODEL §4](../docs/MODEL.md#4-精确性链条)、[BUILD §1](../docs/BUILD.md#1-支持环境)。只复用需要的已验证机制，不改写旧 oracle 或公开语义。
- 模型形状、固定配置及官方来源归 [MODEL §1、§2.4.1](../docs/MODEL.md#241-rope-位置配置)，新增数值和接口只见 [ROPE](../docs/ROPE.md)，实现取舍见 [D0032](decisions/d0032-rope-numerics.md)。同一 P 覆盖一个显式位置的两种配置、完整 Q/共享 KV 正向与 attention 输出逆向；不包含压缩 latent 的位置分组选择、生成或缓存，不扩成通用数学/rotary/tensor 框架。
- 范围外：KV 动态量化与 cache 生命周期、打分/softmax/attn_sink/值聚合、Compressor/Indexer 与跨层共享、mHC/attn_norm attention 子层包装、完整 attention/block/模型、生产权重加载器与解码循环、多 token/batch/prefill 编排、Engram/DSpark/视觉路径、SIMD/CUDA、多卡、融合及性能优化；不承接 P0005、CI 或 bench 工作流。只读镜像与冻结工件不变，VERSION 仅随合并流程递增。
- 知识去向：唯一契约归 ROPE，模型配置澄清归 MODEL §2.4.1，理由归 D0032；前后投影仅引用，不复制或改写其覆盖。参照/生产实际交付后才登记 MODEL §4、BUILD §7，STATUS 只记状态。契约与 D0032 已获批准，覆盖登记随实际交付推进；最终知识审议前 knowledge 保持 pending。

### 最终证据

- 参照阶段，ENV-A：`ref/rope.py` / `_rope_math.py` 已交付，`tests/core/rope_expected.py` 用独立 pi 恒等式、格点/中点与区间构造核对频率、三角及旋转；普通/trace 共核心，完整模型形状实际求值，不依赖旧投影、权重或宿主三角结果作为真值。独立交叉审阅及主代理复核已处置阻塞，审阅摘要见 `scratch/p0040-reference/review.md`。
- 工作树最终集中增量：从 `/tmp` 执行 `PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=error python3 <repo>/tests/core/test_rope.py`，新增 20/20 通过，无 skip、告警或非预期异常，源码起止指纹一致。报告及 stdout/stderr：`scratch/p0040-reference/run-1792586381796190042/`。范围含双配置、完整布局、逐阶段独立期望、真正遗漏 BF16 与 single-FMA 错误链、参数/数值/认证失败及完整 MXCSR/Decimal 环境。Debug/Release 仅配置并以 `ctest --show-only=json-v1` 确认同一新增 `core.rope` 注册，未重复执行两份相同 Python 套件；配置与清单同证据目录上级。不重跑旧全量或真实权重验收，未构建生产目标；未提交工作树证据不代替后续已提交干净复现或人工参照验收。报告 SHA256：`d36cdb20f1f136644463a6d9ab0ff7a1e6c8874683b7a8ca4f25ca8b2eda09ef`；静态仓库检查 `--strict` 为 E=0 W=0 I=0，差异格式与修改页引用检查通过。

- 生产阶段，ENV-A：交付 `df::core::rope_qkv` / `rope_attention_inverse`、同核心 trace、定宽三角认证及三个新增验证目标；频率表完整对照已审参照，模型布局、存储拒绝/提交、无分配与完整 MXCSR 的新增证据到位。只读评审覆盖生产数学、共享字节预检和指定测试片段，无剩余阻塞；见 `scratch/p0040-production/review.md`。
- 最终生产增量由 `scratch/p0040-production/final-evidence.json` 汇总：Debug/Release/core ASan+UBSan 各 9/9 CTest（含新增生产入口及编译选项检查）通过，源码起止稳定，日志见 `run-1792588947763096419/`。初轮 Release 测试分配钩子出现内联误配告警，按既有 noinline 适配模式修正；仅重建 `df_rope_contract` 并在三配置补跑 contract/environment/numeric，各 3/3 通过且无告警或 sanitizer 报告，日志见 `contract-fix-1792589415511409027/`。补证报告 SHA256：`be89a5496092b3f10e2ec02e533caab3eab7bcd05599e2b54d2214e82e9bb21f`；补证只改变测试钩子，生产源、消费者及参照对照执行器未变，不重复原对照。均为未提交工作树增量；未重跑旧参照、旧真实验收或 quant-only，不以此完成已提交干净复现或人工生产关口。严格静态检查 E=0 W=0 I=0，差异格式与修改页引用通过。

### 评审处置

- 2026-10-21：用户同意模型固定双配置、从位置到正/逆旋转的无状态闭环范围并要求开始起草；登记 draft，保留草案及后续契约、参照、生产与最终知识处置的人工审议。
- 2026-10-21：用户批准 P0040 并要求按 D0011 文档减负精神继续；转 active，在 `p0040-rope-closure` 分支形成 ROPE 与 D0032 待审稿，合并重复说明为单一来源引用；契约审议先于参照编码。
- 2026-10-21：用户审议同意 ROPE 契约与 D0032 并要求继续；契约关口通过，D0032 转 accepted，进入独立 Python 参照与新增定向验证，参照验收仍先于生产编码。
- 2026-10-21：用户审议同意已交付参照并要求继续；参照关口通过，继承新增 20/20 及只读审阅证据，进入生产 scalar、公共消费与定向验证，生产及最终知识处置保留人工审议。
- 2026-10-21：用户审议通过生产交付并要求推进下一步；生产关口通过，提交已审实现，推进独立干净检出增量及阶段合入，最终知识处置与结项仍待人工审议。

### 提交

- 待提交。

## 收尾

- 验收或停止依据：待实施与人工验收。
- 知识处置：pending；新增契约、决策及覆盖/运行入口的去向见范围与依据。
- 剩余义务：待验收时核定；当前未移交义务，followups 为空。
