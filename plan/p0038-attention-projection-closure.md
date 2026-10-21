---
id: P0038
title: 建立单 token RoPE 前 Q 与共享 KV 投影的参照、生产 scalar 与真实权重闭环
status: completed
created: 2026-10-19
updated: 2026-10-21
knowledge: updated
docs: [docs/ACTQUANT.md, docs/COMPUTE.md, docs/ATTENTION_PROJECTION.md, docs/MHC.md, docs/MODEL.md, docs/BUILD.md]
bench: []
decisions: [D0011, D0021, D0022, D0025, D0027, D0028, D0030]
followups: []
---

## 意图

接续 FFN 半层交付，以既有激活量化、FP8 点积和 RMSNorm 建立单 token RoPE 前完整 Q 与共享 KV 的独立参照、生产 scalar 及固定层真实权重闭环。

## 验收

- [x] **前置与契约审议**：P0037 生产、真实权重及人工收尾先完成，继承组件证据而不重跑。[COMPUTE §9](../docs/COMPUTE.md#9-单-token-fp8-矩阵投影)、[ATTENTION_PROJECTION](../docs/ATTENTION_PROJECTION.md) 与 D0030 经用户审议后编码，不改写上游数值语义。
- [x] **FP8 单矩阵能力与独立参照**：交付上述契约的矩阵与两支路普通/trace 参照，复用既有组件实际结果。独立期望核对二维 scale、矩阵遍历、完整输出、归一化接线及 BF16/重新量化边界；不以被测包装自身重算为真值。参照及边界证据经用户审议后再实现生产入口。
- [x] **生产入口与同核心观测**：交付 COMPUTE §9.3 与 ATTENTION_PROJECTION §4 的公共入口及消费者，仅依赖公共头和生产库。复用数值核心、普通/观测共核心，直接对照上一级参照，核对实际量化及组合边界；公共能力为全部模型 Q heads 与完整共享 KV，不以单 head 或通用框架代替。
- [x] **联合预检、存储与失败**：依上述契约覆盖尺寸/容量/字节计数溢出、晚行非法权重与 scale、跨支路别名、输入不变及尾部；核对快照/稳定载荷、工作区资源和结果/观测提交。分别验证外部拒绝与中间数值域失败，新增生产成功/失败路径均核对完整 MXCSR，不从上游单组件保证外推。
- [x] **布局与接线错误检出**：覆盖非方阵、多 scale 块、首末输出、行块切换及非 identity norm。错权重行/scale 块、遗漏输出、绕过 q_norm/kv_norm、错中间激活、遗漏/移动 BF16 或重新量化边界，均须在同例正确基线下完成错误求值并产生阶段或输出差异；拒绝、读取/协议及执行器故障不计作数值检出。
- [x] **固定层真实权重闭环**：按 ATTENTION_PROJECTION §5 绑定 `layers.0.attn` 全部投影及 norm 载荷，以实际 dtype 独立核对字节、读取区间及指纹。可复现的人工有限 BF16 输入经过实际两支路，q_norm 结果进入 wq_b，完整 Q/KV 及各边界对照参照；保留快照、源码/执行器、输入与载荷身份。缺权重或执行器故障非零退出、不 skip；不新增格式或生产加载器，不将人工输入称为真实模型激活。
- [x] **增量复现与成本控制**：在已提交干净检出、源码目录外完成 ENV-A 的 Debug/Release 及既有 sanitizer 范围内适用增量，无 skip、告警或非预期报告。仅运行新增矩阵、组合、绑定、消费者及实际修改影响的定向回归；不扩大 scope，不重跑旧全量、码点/非线性全域证明、无关变体或旧真实验收。新真实闭环在合成与静态审阅稳定后集中运行，同输入参照供普通/观测和多执行器复用；有效性问题说明影响范围后定向补证，不削减新增验收。不设性能门槛，不据运行成本推断引擎性能。
- [x] **治理、知识与人工收尾**：短命分支实现，量化/计算提交携带有效 `Oracle:`；严格范围审计、格式及修改页引用通过。契约、参照、生产/真实权重及最终知识处置分别人工审议；依 D0011 分别登记参照、生产及真实权重覆盖，回填运行入口与 knowledge/followups，同步 STATUS。阶段合入不替代结项。

## 记录

### 范围与依据

- 推进顺序为 P0037 后开展本项，不接收其义务。基础：P0014/P0017 激活量化、P0027/P0028 FP8 点积、P0029/P0030 共享专家矩阵模式、P0035/P0036 RMSNorm、P0033 权重绑定；环境引用 [BUILD §1](../docs/BUILD.md#1-支持环境) ENV-A。
- 模型常量与 dtype 见 [MODEL](../docs/MODEL.md)，覆盖边界见其 §4；接线与官方来源见 ATTENTION_PROJECTION，独立矩阵见 COMPUTE §9。既有共享专家私有矩阵不代替新入口验收；仅局部提取必要机制，不复制数值核心、修改旧公开语义或重构通用框架。
- 本项止于 RoPE 前投影，不扩入 RoPE/cache、Compressor/Indexer、跨层复用、打分/输出投影、mHC/attn_norm 包装、完整 block/模型、Engram/DSpark/多模态、多 token/batch、真实激活/质量、生产加载器、新格式、SIMD/CUDA、多卡、融合及性能优化；不承接 P0005、CI 或 bench 工作流。只读镜像与冻结工件不变，VERSION 仅随合并流程递增。
- 知识去向：契约归 COMPUTE §9、ATTENTION_PROJECTION，理由留 [D0030](decisions/d0030-attention-projection-composition.md)，覆盖归 MODEL §4，操作入口归 BUILD §7；STATUS 仅记状态。

### 最终证据

- 参照阶段，ENV-A：`374641b88faee9a499f21f8d55e69ee4726dde17` 独立 `--no-local` 干净检出至 `/tmp/p0038-reference-clean-9x2isa0d/repo`；源码外 Debug/Release 各 2/2 CTest（矩阵 18 项、组合 21 项）通过，无 skip/告警。起止 dirty=false、全部 tracked 文件指纹一致；两种 sanitizer scope 均未注册新增 Python 套件，本阶段无适用生产 sanitizer 执行。命令、身份与日志见 `scratch/p0038-reference/clean/incremental.json`；汇总脚本曾因 CTest 摘要措辞中断，复用已成功 Debug，仅续跑余项，源码未变。
- 独立审阅无阻塞：矩阵布局/量化消费、组合接线、完成求值的错误变体与实际 faulty trace、BF16 边界遗漏、真实中间溢出拒绝及最终 Inf/NaN、环境保证均有增量证据。完整模型形状仅为受控接线探针；覆盖边界见 MODEL §4。D0011 减负保留契约、锚点与全部验收义务，已 accepted 的 D0030 未重写。
- 参照实现范围 `7e2ca71..374641b` 严格审计 E=0 W=0 I=0，差异格式及修改页 271 条本地引用通过；旧 oracle、冻结材料与只读镜像未变。
- 生产阶段，ENV-A：`5ca5688b4ea91d38c86ae1df656a307043ba27b9` 独立 `--no-local` 干净检出至 `/tmp/p0038-production-clean-mmjz2g6a/repo`，源码外 Debug/Release 各 17/17、quant/core ASan+UBSan 各 9/9 CTest 通过，无 skip、告警或 sanitizer 报告。335 个 tracked 文件起止指纹一致，dirty=false；仅运行新增路径、点积核心提取影响的回归和对应编译选项检查。命令、执行器身份及日志见 `scratch/p0038-production/clean/incremental.json`；独立证据审阅无阻塞。
- 固定真实快照 `2cba9e42aa026125f3ed06c6d98c1db82f7ca027`，同一干净检出、ENV-A：八张量共 51,171,584 字节独立绑定；单个人工有限 BF16 输入，一次组合参照供 Debug/Release 普通及观测复用。每执行器 15 个比较条目、114,792 项，共 229,584 项通过；Q/KV 及九个观测边界的两侧指纹一致。报告见 `clean/real/report.json`，SHA256 `fb10e4db0303cd499629dca3587f487f091e4cbc73866423d806aa0194d720d4`；退出 0、dirty=false、源码及执行器指纹不变。独立证据审阅无数值或身份阻塞；成功子执行器的 stderr 未单独留存，不据 PASS 日志宣称真实子进程绝无告警。真实证据与最终知识处置的人工关口随本次收尾完成，见评审处置。
- 生产实现范围 `8fafd0b..5ca5688` 严格审计 E=0 W=0 I=0；新增操作入口/覆盖登记及原契约路由保持单一来源。代码/测试/绑定工具独立审阅无剩余阻塞，证据提交与后续合并另核对范围和版本。

### 评审处置

- 2026-10-19：用户同意范围与顺序，授权起草 P0038。
- 2026-10-19：用户审议通过草案并授权推进，先完成 P0037。
- 2026-10-20：用户要求启动本项；转 active，形成契约与 D0030 审议稿。
- 2026-10-20：用户同意规划文档并授权实现；契约关口通过，D0030 转 accepted。
- 2026-10-20：用户同意参照实现，授权按 D0011 减负并推进合入；参照关口通过，阶段合入后本项保持 active。
- 2026-10-20：参照已合入 `8fafd0b`；用户要求继续实现，在 `p0038-attention-projection-production` 推进生产 scalar、定向验证与固定层真实权重入口，最终人工验收保留。
- 2026-10-20：用户审核同意已交付生产实现并要求推进下一步；据此提交已审实现与必要知识登记，进入干净检出增量及固定层真实权重验证，最终收尾仍以验收证据和人工关口为准。
- 2026-10-21：用户在已说明真实证据与知识处置待审的上下文中明确“我审核通过p38 的实现，帮我继续推进它”；据此继承既有干净与真实权重通过证据及已归档知识，完成最终收尾，同步 completed、knowledge updated 与 STATUS，不重跑测试；本次批准不追溯改写先前合入的授权记录。

### 提交

- `374641b`：已审矩阵/前投影参照、定向测试与单一来源文档；携带两个新增测试的 `Oracle:`。
- `6c10822` / `8fafd0b`：参照干净证据及阶段合入，版本随合并递增，本项保持 active。
- `5ca5688`：已审生产 scalar、定向测试、真实权重绑定工具及知识登记；携带新增矩阵/组合与受影响点积的 `Oracle:`。
- `aaff7ac` / `e83f7b0`：归档生产干净与固定层真实证据并阶段合入；当时保留最终人工审议，本项未结项，版本随合并递增至 0.1.38。
- 本次仅提交人工验收与结项簿记，同步 STATUS；不重复合入生产分支，不递增 VERSION。

## 收尾

- 验收或停止依据：用户本次审核通过实现并授权继续推进；继承 `5ca5688` 的干净四配置增量、固定真实权重闭环及独立审阅证据，完成最终人工收尾。真实报告指纹与归档一致，不重跑测试；不宣称真实模型激活、完整 attention/block、官方 GPU 等价或性能成立。
- 知识处置：updated；契约归 [COMPUTE §9](../docs/COMPUTE.md#9-单-token-fp8-矩阵投影) 与 [ATTENTION_PROJECTION](../docs/ATTENTION_PROJECTION.md)，参照/生产/真实权重覆盖归 [MODEL §4](../docs/MODEL.md#4-精确性链条)，操作入口归 [BUILD §7](../docs/BUILD.md#7-测试清单)，选择理由留 [D0030](decisions/d0030-attention-projection-composition.md)；本次复用已归档知识完成处置，无需新增事实正文。
- 剩余义务：无本项遗留或对外移交义务，followups 为空；RoPE 及后续注意力组合属于独立后续方向，尚未立项，P0005 与其他范围外工作不变。
