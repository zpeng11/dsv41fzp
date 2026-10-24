---
id: P0044
title: 建立显式窗口快照上的 layer.0 单 token 纯 SWA 完整 Block 参照、生产 scalar 与真实权重闭环
status: active
created: 2026-10-24
updated: 2026-10-25
knowledge: pending
docs: [docs/SWA_BLOCK.md, docs/SWA_SUBLAYER.md, docs/FFN.md, docs/MHC.md, docs/MODEL.md, docs/BUILD.md]
bench: []
decisions: [D0011, D0029, D0035, D0036]
followups: []
---

## 意图

接续已结项的纯 SWA Attention 子层与 FFN 子层，将两个可独立消费的半层串成 layer.0 的单 token 完整 Block。成功交付是独立组合参照、生产 scalar 和固定层真实 checkpoint 的贯通证据，证明残差、pre 与当前 KV 在整层中的接线及成功后交付；历史仍由调用方显式提供和管理，不扩成有状态推理引擎，也不将首层闭环外推为所有层或完整模型成立。

## 验收

- [x] **前置与组合契约审议**：继承 P0037、P0043 及其上游已通过证据，不重跑前置验收。新增契约唯一见 [SWA_BLOCK](../docs/SWA_BLOCK.md)，取舍见 D0036；用户本次审议通过契约与决策，进入参照编码，不改写旧子层数值语义。
- [x] **独立组合参照**：交付 SWA_BLOCK §2～§3 的普通/trace 共核心入口，实际复用两个已验收子层。独立期望、新增接缝和综合增量证据均已获用户本次审议通过，进入生产编码；小尺寸真实组件链、受控完整形状接线与边界注入的证据边界保持不变。
- [x] **生产入口与同核心观测**：交付 SWA_BLOCK §4 的完整模型生产 scalar、构建接线及公共消费者，直接对照上一级 Block 参照。两个半层实际串接、三个正式结果及同核心 Block 观测已验证，生产实现获用户本次审议通过。
- [x] **联合预检、存储与资源**：依 SWA_BLOCK §3～§4 验证联合预检、跨子层/嵌套存储分离、输入及尾部保护、FFN 失败不交付、成功无分配与完整 MXCSR。代表性别名覆盖及受控接缝的证据限定见下；工作树结果获用户本次审议通过，正式干净复现已完成，证据见下。
- [x] **组合数值域与错误检出**：依 SWA_BLOCK §1～§2 完成 pre/残差/位置历史/BF16 接缝及错误接线验证，每类以同例正确基线与完成求值后的差异检出；失败交付以正式存储不变性另验。用户本次通过上述工作树证据及其受控边界限定，不外推完整 Block 非有限路径可达。
- [x] **固定层真实权重贯通**：交付 SWA_BLOCK §5 的 layers.0 联合绑定工具与测试专用执行器，独立核对两组真实载荷字节绑定。同一组人工残差、非默认 pre、position/history 实际贯穿整层，三个正式结果及全部 Block 接缝对照一次新参照；不得拼接旧报告或沿用旧专家选择/旧输出。报告保存身份、共享输入、载荷指纹、读取边界及退出证据，缺材料或执行器故障非零退出、不 skip。
- [x] **增量复现与成本控制**：合成验证与静态审阅稳定、生产实现经用户审议后，在已提交干净检出及源码目录外完成 ENV-A 的 Debug/Release/core ASan+UBSan 适用新增增量，无 skip、告警或非预期报告，不扩大 sanitizer scope。只运行新增 Block、联合绑定、公共消费及实际受影响回归，不重跑旧全量或旧昂贵真实验收。正式真实组合集中运行一次，同一输入的一次参照供普通/观测及多执行器复用；有效性问题说明影响后定向补证，不以成本跳过新增验收，不设性能门槛。
- [ ] **治理、知识与人工收尾**：实现走本项短命分支，提交具有效 Oracle，严格仓库纪律、差异格式和修改页引用检查通过。用户分别审议契约、参照、生产及最终正式证据/知识处置，最终批准后才结项。依 D0011 完成唯一归档、实际覆盖与运行入口登记，回填 knowledge/followups 并同步 STATUS；提交或阶段合入不代替人工关口。

## 记录

### 范围与依据

- 前置为 [P0037](p0037-ffn-sublayer-closure.md) 的 FFN 子层与 [P0043](p0043-swa-attention-sublayer-closure.md) 的纯 SWA Attention 子层，均已结项且无向本项移交的义务。既有契约只引用 [SWA_SUBLAYER](../docs/SWA_SUBLAYER.md)、[FFN](../docs/FFN.md) 及其上游；模型事实引用 [MODEL](../docs/MODEL.md)，环境限 [BUILD §1](../docs/BUILD.md#1-支持环境) ENV-A。
- 官方 Block 接线依据为只读镜像 `third_party/reference/inference/model.py:976-994`；残差经 Attention 更新后再进入 FFN，Attention 的 pre 供 FFN 折叠，FFN 的 pre 供下一子层。初始 pre 与层间传递依据为同文件 `1159-1163`、`1259-1268`。本项只验证 layer.0；layer.1 的 Engram 与其他层的压缩/索引等差异见 MODEL，不泛称所有纯 SWA 层闭环。
- 唯一组合契约见 [SWA_BLOCK](../docs/SWA_BLOCK.md)，理由见已批准的 [D0036](decisions/d0036-swa-block-composition.md)；沿用既有 image_token/bias_vl 选择，正式真实权重采用文本路径。具体输入、接线、观测和失败语义不在本记录重复。
- 同一 P 保留契约、参照、生产、正式真实组合及人工收尾的先后关口。参照、生产入口、四个新增目标与联合工具已获批准并提交；独立干净增量及正式真实组合通过，最终正式证据与知识处置仍须人工审议。仅局部提取两子层私有预检与范围枚举，旧算术及公开行为不变；未修改旧 oracle。
- 知识去向：SWA_BLOCK 承载唯一新增契约，D0036 只记理由，既有子层规则只链接；交付时 MODEL §4 登记覆盖、BUILD §7 登记运行入口与增量策略，状态只进 P/STATUS。契约稿形成不代表知识处置已通过，knowledge 保持 pending。
- 范围外：layer.1 及 Engram、多层/完整模型、Compressor/Indexer/top-k 与相关动态量化、跨层共享/CED、缓存所有权及生命周期、多步 decode、多 token/query/batch/prefill、embedding/head、DSpark、多模态流水线、生产加载器/新 pack、SIMD/CUDA/多卡、融合及性能优化。不承接 P0005、CI 或 bench 工作流，不改只读镜像、冻结工件或手工修改 VERSION，不声明 minor 里程碑。

### 最终证据

- 已审参照，ENV-A：`ref/swa_block.py` 与独立期望/新增驱动综合覆盖 26 项（24 项未变结果 + 2 项修复后补跑），驱动 error/skip/无匹配退出 1/1/2；Debug/Release 同一 Python 注册复用一次数值结果，sanitizer scope 不注册参照。报告 `scratch/p0044-reference/review-delta-1792851111684734652/reconciled.json`，SHA-256 `dddde414a0cb9e61f3120d6c1bbdaa09a42631d925b732aa066560143e245e9b`。用户已审议通过；小尺寸真实链、完整形状受控探针和边界注入区分，不称全模型可达。
- 生产工作树，ENV-A：源码外构建四个新增目标，Debug/Release/core ASan+UBSan 无告警；公共完整形状消费、契约/环境及编译选项综合为 5/5、5/5、4/4。scalar 驱动跨三执行器综合 9/9（首轮 8 项 + runtime 修复后 1 项）；联合权重合成绑定/协议/身份驱动 19/19。初始无效 MoE 溢出夹具与零权重最终输出敏感性断言已修，分别定向补跑三配置 contract/environment 2/2 及 Python runtime 1/1，未重跑长数值；不称首轮 CTest 全过。生产核心与参照未因修复改变，无 skip 或最终 sanitizer 报告。
- 生产综合报告 `scratch/p0044-production/reconciled.json`，SHA-256 `4ee37d5de2d034e7de0610a659d4c9401955991f0a6d669b71cefb46812cba26`，内含首轮失败、定向修复、19 项合成绑定、源码/执行器身份及日志指针。各有效窗口稳定，dirty=true、非 formal_clean；初始核心窗口明确排除尚在补证的两个工具 Python 文件，其最终身份由合成窗口另验。两子层私有预检提取另经 Release/core ASan 的原契约定向回归各 2/2；一次误将 libasan 预载编译器的 GCC leak 记录保留，修正为仅测试运行预载后恢复通过，不关闭 sanitizer。
- 覆盖限定：真实 Block runtime 证明 Attention 完成后 FFN mHC 投影失败不交付正式结果；真实 `hc_post → ffn` 有限域接缝三配置各 1/1 为受控组件边界，未证明完整 Attention/Block 产生 Inf 的全链可达。跨半层别名测试为代表类，不称逐 90 前缀穷举。联合工具消费同一合成输入与完整表，已独立核对 actual loader 字节/混合 dtype、全专家 descriptor、模块/loader 导入身份、全链漂移和八字段篡改；不替代真实快照。核心、测试、工具及修复独立审阅无剩余阻塞，生产及工作树证据已获用户批准；以下为其后形成的独立正式证据，尚不代替最终人工审议。
- 已提交干净增量，ENV-A：实现 `1bb7cf53e607c383a3a4411fea4bb1660b75ac0a` 经 `git clone --no-local --no-checkout` 独立 detached 检出到 `/tmp/p0044-clean-quql47o1/repo`，三构建目录均在源码外；四个新增目标及依赖无告警，公共消费、契约/环境及编译选项 Debug/Release/core ASan+UBSan 为 5/5、5/5、4/4，scalar 9/9（含两个驱动控制例），联合绑定合成 19/19。两个 Python 驱动各运行一次、各绑定三个执行器，不重跑旧套件。454 个跟踪文件起止逐字节匹配提交 blob，dirty=false，十二个执行器身份稳定；17 条命令无测试 skip、告警或 sanitizer 报告，未续跑。报告 `scratch/p0044-clean/formal-1792864703025987927/report.json`，SHA-256 `198924639ec9758808b1d0df72ebf0dd4b0e95f34e61fb7cc064389c513a81e0`。
- 正式真实组合，ENV-A：同一干净提交绑定快照 `2cba9e42` 的 layers.0 全部 2333 原始张量（Attention 17、FFN 2316），含完整 384 专家表；wo_a 生产转换 33554432 个 BF16 值全量对照通过。人工残差/非默认 pre/历史在 p=65 实际贯穿 Attention 与 FFN，一次新 Block 参照供 Debug/Release 普通/trace 复用，166944 项比较通过（124952 项对参照、41992 项普通/trace 互比）。报告同目录 `formal-swa-block-1792869927705201173.json`，SHA-256 `69d97f7eab72da001a69185c1d77b5b5aa976b7d2cebd542cfdfb1df511faf2e`；formal_clean、dirty=false、无期望缓存，原始/转换载荷、114 源文件、28 模块及两执行器身份窗口稳定。仅证明该人工输入的首层文本路径，不证明真实模型激活、连续缓存轨迹或其他层。
- ASan 环境只注入三个指定 C++ CTest 和 Python 驱动的指定 ASan C++ 子进程；CTest、编译器、编译选项检查及 Python 驱动本体均不预加载 libasan，不关闭检查、不改系统配置。源码外生成的 CTest 环境块及实际注册属性有独立身份记录。验证驱动的预审修复未改生产实现；不影响本次 fresh 运行的二次 resume 错误拒绝未用于任何证据复用。最终报告独立只读审阅无阻塞，34 份命令日志及全部原始载荷指纹核对一致；转换临时文件已清理，复核依据为封存的全量比较与起止身份。完整专家表绑定不等于未选专家全部数值求值。

### 评审处置

- 2026-10-24：用户同意 layer.0 单 token 完整 Block 范围并授权起草 P；登记 draft，保留各阶段人工关口。
- 2026-10-24：用户审议同意本 P 并要求继续推进和实现；转 active，建立 `p0044-swa-block-closure` 分支，形成 Block 契约及配套决策审议稿。
- 2026-10-24：用户审议通过 SWA_BLOCK 契约与 D0036 并要求继续；D0036 转 accepted，进入独立组合参照阶段。
- 2026-10-24：用户审议通过组合参照与综合增量证据并要求继续；参照关口通过，进入生产 scalar、增量验证和联合权重工具阶段。
- 2026-10-25：用户审议批准生产实现及工作树综合证据并要求继续；据此提交已审实现，推进独立干净增量、正式真实组合及通过后的阶段合入，最终知识处置和结项仍保留人工审议。

### 提交

- `1bb7cf5`：已审契约、参照、生产及联合权重工具/验证入库，携带有效 Oracle；VERSION 保持 0.1.43。
- `046032c`：归档独立干净增量与正式真实组合，保留最终人工关口。
- 本次以 `--no-ff` 阶段合入 main，VERSION 从 0.1.43 递增至 0.1.44；实现与正式受测 `1bb7cf5` 保持一致，P 仍为 active、knowledge pending。

## 收尾

- 验收或停止依据：当前为 active，契约、组合参照及生产工作树证据已获人工批准；已提交独立干净三配置增量及正式固定层真实组合通过，依既定授权完成阶段合入。最终正式证据和知识处置仍须人工审议，不以通过测试或阶段合入替代结项。
- 知识处置：pending；新增 Block 契约与操作知识按上述去向交付，经最终人工审议后回填，不以既有半层材料替代新增接缝知识。
- 剩余义务：最终正式证据、知识处置与结项仍待人工审议；范围外方向不预建移交义务，followups 暂为空，结项时据实际情况核对。
