# AGENTS.md

dsv41fzp 是 DeepSeek-V4.1-Flash 的单机柜推理引擎：单一模型特化，只把这一个模型在一种硬件形态（双路 CPU + 2/4 卡具备 GPU P2P 的单机柜，NVLink 非必选）上跑好。模型事实见 [docs/MODEL.md](docs/MODEL.md)，目标硬件见 [docs/HARDWARE.md](docs/HARDWARE.md)。

本文件只收规则与路由。知识在 `docs/`（按领域组织，单一信息源），状态在 `plan/STATUS.md`。文中 `待填` 为占位，替换前对应条目不生效。

## 仓库地图

| 位置 | 角色 |
| --- | --- |
| `docs/` | 按领域组织的当前设计、契约与测量；数字带来源标记与测量环境 |
| `plan/` | 工作项（P）、决策（D）与 `STATUS.md`；只记结论与证据指针 |
| `ref/` | Python FP32 oracle，验证链之根 |
| `include/df/` | 对外入口的公共头 |
| `src/` | 引擎，按域分模块（`src/quant` 是量化格式唯一真源） |
| `tests/` | 按域分树；`tests/data/` 字节冻结 |
| `bench/` | `results/` 日期-主题实验记录；`prompts/` 冻结提示词 |
| `tools/` | pack 转换、真实权重对照、硬件资质、仓库检查 |
| `data/` | 专家热度画像、放置计划、路由 trace |
| `third_party/reference/` | 官方仓库非权重镜像，只读，只做仲裁 |
| `deploy/` | 机柜部署器 |
| `serve/` | OpenAI/Anthropic 兼容 API + monitor |
| `scratch/` | 临时草稿、成本推算、中间证据；git-ignore |

## 规则

1. **可追溯**——commit、测试、bench 记录引用 plan 编号（`P<NNNN>` / `D<NNNN>`，扁平递增、四位零填充、永不复用）。
2. **简洁注释**——注释只解释函数/类等代码块整体，不写改动细节。
3. **写结论，不写过程**——docs 与 plan 不写评审叙事、自证、否定式免责与范围外清单。须用户确认的写入：新建 docs 页、接受或取代 D、修改 P 的验收条件。active P 范围内的领域页事实更新随交付进行，在合入关口一并审阅。
4. **防御只在对外边界**——只有 `include/df/` 对外入口校验调用方输入；内部组合以 debug 断言表达前置条件，不重复子组件已做的校验。
5. **宪法自缚**——本文件的修订须用户确认。

## 工作流

- **工作项**：一个 P 对应一个对外可观察的能力里程碑；P 内提交按逻辑变更切分，可跨目录。最小提交形状为「实现（≥1）→ 收尾（1）→ 合并（1）」：启动关口批准后，P 可在首个实现提交登记为 active；收尾提交合并证据、状态翻转、STATUS 与 docs 指针。人工关口仍为启动与合入两道；其间按验收条件自主推进。文件 `plan/p<NNNN>-<slug>.md`，状态 `draft → active → completed | abandoned`，终态不重新激活。结构与上限见 `plan/TEMPLATE.md`。P/D 状态翻转与 `plan/STATUS.md` 在同一提交内同步。
- **决策**：`plan/decisions/d<NNNN>-<slug>.md`，状态 `proposed → accepted | rejected | superseded`；被取代时新建 D，`replaces` / `superseded-by` 互链。
- **历史**：终态 P/D 原样冻结，不改写、不移动、不删除，默认不读。
- **验证**：每段快代码都有已验证的慢参照，parity 只对照验证链上一级。每个里程碑 P 定义黄金回归，组成由数值影响面决定：修改默认 C++ scalar、量化格式或权重绑定时对照 `ref/` 并按受影响 spec 执行真实权重短步对照；保留默认 C++ scalar 且经运行时开关切换的下游 CPU 加速路径直接对照默认 C++ scalar（关 vs 开，位精确路径验证逐位一致与 MXCSR/ASan，非位精确整数格路径另加误差界与冻结语料质量门禁），不重跑单线程 Python 真实权重或全模型参照；零数值影响路径只跑小尺寸 parity/契约并在收尾记录理由；重构与删除以其通过为门禁。每提交跑定向测试，每 P 收尾跑全量 CTest 与组级 ASan。每个组件只保留数值 parity 与必要的 environment；对外边界另加 consumer 与 contract；测试替身自测不计验收。
- **git**：trunk-based，`main` 始终可构建。实现走短命分支 `p<NNNN>-<slug>`，`--no-ff` 合入，合并 subject 以 `Merge P<NNNN>` 开头。提交 subject `<P|D 编号> <area>: <论断句>`，area 记主变更域，不要求每个变更文件落在该目录；docs、tests、plan 随所属变更同提交。性能论断带 `Bench: bench/results/<日期-主题>`，kernel 与量化数值变更带 `Oracle: <parity 测试路径>`。`meta:` 仅限不改行为的维护提交。
- **引擎版本**：根目录 `VERSION`（`0.<minor>.<patch>`），每次 `--no-ff` 合入 patch+1，minor 绑定里程碑 P。工作树脏时版本串加 `+dirty`。bench 与真实权重对照 manifest 必含 `version`、`git_sha`、`dirty`。
- **构建**：`待填`。
- **bench**：`待填`。
- **机械执法**：`python3 tools/check_repo.py [--range A..B] [--strict]`，CI 与每次合入前必跑；规则映射见其文件头。执法只设下限（编号、版本、冻结区、上限、互链），不要求逐目录提交或最大化证据。

## 禁区

- `third_party/reference/` 只读，不参与构建。
- `bench/prompts/` 与 `tests/data/` 字节冻结；改动即新工件，须重算 manifest。
- `ref/` 不因引擎实现不便而修改；oracle 自身有误时单独提交并写明依据。
- 状态不进 docs（进 `plan/STATUS.md`）。
- 生成物不进 git。

## 补充约束

- 性能与资源论断必须有测量（引擎版本 + bench 目录 + 硬件环境）；正确性论断以测试路径为据。模型数字一律引用 `docs/MODEL.md`。
- 优化路径必须带运行时开关，开关两侧都有测量数字。
