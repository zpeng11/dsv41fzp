---
id: D0062
title: CPU 加速路径验证链与黄金门禁并行化补充
status: accepted
created: 2026-12-02
updated: 2026-12-02
replaces: []
superseded-by: []
---

## 背景与问题

截至引擎 `0.1.86`（P0086），主干 40 层、Engram 供行与 `df_model_run` 的 CPU scalar 路径已全部通过 Python `ref/` 与真实 checkpoint 对照（[MODEL §4](../../docs/MODEL.md#4-精确性链条)）。后续工作重心转向 CPU 多核线程池（`src/platform/`）、算子并行与 SIMD/VNNI（`src/kernels/cpu/`）加速。

现有治理执行中存在两项瓶颈：

1. **下游加速重复触发单线程 Python 真实权重参照**：`MODEL §4` 已确立「将来的 SIMD/CUDA kernel 只对照同契约的生产 scalar」，但 `AGENTS.md` 工作流·验证与 `D0061` 结论 4 仅以「改变数值路径时含真实权重短步对照」表述，导致 P0082、P0084、P0085 三个保留默认 scalar 不变的运行时开关优化均重跑 `tools/ckpt_check.py ratio1_full_block`（单次 2,528–2,549 s，约 42 分钟，耗时集中在单线程 Python 参照）；全模型首步 Python 参照耗时达 105,746 s（29.4 小时）。
2. **收尾全量 CTest 被少量单体单线程 `golden` 阻塞**：`tests/` 共登记 43 项 `golden` 测试，P0085 收尾全量 Debug/Release 仍需 3,613 s / 3,048 s（60 / 51 分钟），其中 `artifact.model_runner.test_shape` 单项 392.7 s、`block.encoder_group.contract` Debug 331.6 s（ASan 732.5 s）。多项测试把相互独立的 suite、场景或 MXCSR 组合串行绑在单个 CTest 进程内，且重测试排在注册尾部，无法利用多核 `ctest -j`。

## 决策驱动

- 严格遵守 `MODEL §4` 单级验证链：每级只对照直接上一级，不跨级重算已验证的慢参照。
- 加速开发必须保持快速反馈循环，同时不降低位级等价、浮点环境、内存安全或端到端质量保证。
- 区分「位精确加速」与「非位精确整数格/近似加速（如 `K-E6` AVX-512 VNNI）」，给出各自可判定的机械验收门槛。

## 备选方案

- 维持每项 CPU 优化重跑 `tools/ckpt_check.py` Python 参照：每次优化浪费 42 分钟至 29 小时计算已锁定真值，且不增加比 C++ scalar 对照更多的缺陷检出；否决。
- 直接删除或缩减 `golden` 测试用例：削弱已有 20/40 层组合与 MXCSR 回归覆盖；否决。
- 采纳：以本 D 补充 `D0061` 与 `MODEL §4`，明确下游 CPU 加速直接以已验证 C++ scalar（开关关 vs 开）为参照，分两档定义位精确与非位精确验收门槛，并规定 `golden` 单体测试无损分片与 `COST` 调度规则。

## 结论

2026-12-02 经用户审议接受，同提交修订 `AGENTS.md` 工作流·验证段。本决策作为 `D0061` 与 [MODEL §4](../../docs/MODEL.md#4-精确性链条) 的补充规则生效：

### 1. 数值变更分流与验证链直接上一级

按变更在验证链上的层级确定参照与门禁：

| 变更类别 | 直接上一级参照 | 真实权重验证要求 |
| --- | --- | --- |
| **A. 上游 scalar / 格式 / 权重绑定变更**（改动默认 C++ scalar 算术、`src/quant/` 格式契约或 checkpoint 张量布局/加载绑定） | Python `ref/` | 按 `D0061` 执行受影响 `tools/ckpt_check.py <spec>`；全模型首步 `model_runner` 仅在模型级绑定或 `ref/` 变更时执行，来源指纹一致时复用已缓存工件（[BUILD §7.7](../../docs/BUILD.md#77-真实-checkpoint-离线验证)） |
| **B. 下游 CPU 加速路径**（线程池、`src/kernels/cpu/` SIMD/VNNI、行/头/注意力并行等，**保留未修改的默认 C++ scalar 且经默认关闭的运行时开关切换**） | 已验证的默认 C++ scalar（开关关 vs 开） | **禁止强制重跑单线程 Python 真实权重参照（`tools/ckpt_check.py` Python 求值）或全模型 Python 推理**；改由 C++ 开关关 vs 开直接对照（见第 2、3 节） |
| **C. 零数值影响变更**（runner IPC、serving 循环、codec、测试分片、工具与文档） | 既有小尺寸测试与契约测试 | 不触发真实权重 Python 参照，收尾记录零数值影响依据（沿用 `D0061`） |

### 2. 位精确 CPU 加速路径验收标准（Tier B1）

适用于不改变数值契约的加速路径（如持久化线程池、`head` / `attention_body` / 投影 / 专家并行、查表及保持 [QUANT §5](../../docs/QUANT.md#5-分组点积) 顺序 R32 的 SIMD）：

1. **小尺寸逐位对照**：默认 scalar（关）vs 加速路径（开）在相同输入下逐位一致，覆盖普通、construction-bound、trace 入口、非整除分片、worker 边界及回退路径。
2. **环境与内存安全**：调用线程与 worker 线程满足 [BUILD §7.2](../../docs/BUILD.md#72-八模式-mxcsr) 八模式 MXCSR 保持、异常传播与失败原子性，通过受影响组级 ASan + UBSan。
3. **真实权重 C++ 关/开直对**：在真实 checkpoint 上直接对比默认 C++ scalar（关）与加速路径（开）的完整 logits 位模式、输出 token 与解码文本（如 `df_model_run` 多步或对应 `df_*_ckpt_exec`），不调用 Python `ref/`。
4. **性能门禁**：在冻结提示词上按 AB/BA（关/开/开/关）独占锁测量，两侧完整 logits 逐位一致，归档至 `bench/results/`（含 `version`、`git_sha`、`dirty`、硬件与亲和）。

### 3. 非位精确 / 整数格 CPU 加速路径验收标准（Tier B2，如 `K-E6` AVX-512 VNNI）

适用于改变归约顺序、采用 int8 整数格（`vpdpwssd`）或近似算术的 CPU 加速路径：

1. **默认安全回退**：运行时开关默认关闭，默认 C++ scalar 路径保持未修改且位精确。
2. **小尺寸误差界与安全**：相对 C++ scalar（关）验证受控分布与真实尺度激活下的最大绝对误差、相对误差与余弦相似度（阈值在对应 kernel D/P 锁定），覆盖有限域拒绝、NaN/Inf 处理、八模式 MXCSR 保持与组级 ASan/UBSan。
3. **冻结语料端到端质量门禁（C++ 关 vs 开，无 Python 推理）**：在冻结 `bench/prompts/` 语料上对比默认 C++ scalar（关）与加速路径（开）：
   - 多步贪心 token 一致率与 logits 误差/top-1 匹配率；
   - 短文本与代码提示词的困惑度 / NLL 偏差；
   - 长上下文 needle 检索正确率与 DSML 工具调用解析有效率。
4. **性能门禁**：与第 2 节相同，按 AB/BA 记录开关两侧测量及质量门禁结果至 `bench/results/`。

### 4. 慢速 CTest `golden` 无损分片与调度策略

1. **覆盖不减**：分片与并行化不得删除既有断言、测试情景、MXCSR 模式或合成 checkpoint 步数。
2. **细粒度可并行注册**：单体 `golden` 测试按独立 `--suite`、测试类、场景（如空历史 / position 127 预填 / position 513 探针）或 MXCSR 舍入分片拆分为独立 CTest 条目，供 `ctest -j` 满载多核执行。
3. **LPT 优先调度**：对重型 `golden` 条目显式设置 CTest `COST` 属性，使长测试优先启动，消除并行尾部等待。
4. **`golden` 标签边界**：`*-fast` preset 仍排除 `golden` 以维持提交级快速反馈；原 `golden` 拆分后的子项保留 `golden` 标签，除非实测 Debug 与 Release 均稳定低于 5 s 且不导致 `*-fast` 超出 2 分钟目标。
5. **合成小尺寸 Python 参照缓存（可选）**：仅限确定性合成小尺寸测试（如 `artifact.model_runner.test_shape`、`block.model_forward.parity`），允许将 Python 参照结果缓存在 `build/<preset>/test_cache/`（git-ignore），缓存键必须包含 `ref/**/*.py`、`tools/**/*.py`、夹具源码与合成 checkpoint 的完整 SHA-256，提供 `--no-ref-cache` 强制重算；C++ 执行器本身永不缓存。

### 5. `AGENTS.md` 与 `tools/check_repo.py` 影响

- **`AGENTS.md` 修订**：按 `D0061` 先例随本 D 以 `D0062 plan:` 直接提交 `main`，修订工作流·验证段。
- **`tools/check_repo.py` 维持现状**：
  - `ORACLE_OBLIGED_PREFIXES` 已覆盖 `src/kernels/`、`src/quant/` 与 `include/df/quant/`，下游加速提交在 `Oracle:` trailer 中指向其 C++ 关/开 parity 测试即可满足机检。
  - `FROZEN_PREFIXES` 对 `bench/prompts/` 的触碰保持 `[W] AGENTS:禁区`：首次冻结基准语料时由合入关口按 `P0008` 惯例人工确认放行，合入后 `--audit --strict` 自动降为 `I`；语料完整性由 CTest 校验脚本独立验证。

## 条文修订

`AGENTS.md` 工作流·验证段替换为：

> - **验证**：每段快代码都有已验证的慢参照，parity 只对照验证链上一级。每个里程碑 P 定义黄金回归，组成由数值影响面决定：修改默认 C++ scalar、量化格式或权重绑定时对照 `ref/` 并按受影响 spec 执行真实权重短步对照；保留默认 C++ scalar 且经运行时开关切换的下游 CPU 加速路径直接对照默认 C++ scalar（关 vs 开，位精确路径验证逐位一致与 MXCSR/ASan，非位精确整数格路径另加误差界与冻结语料质量门禁），不重跑单线程 Python 真实权重或全模型参照；零数值影响路径只跑小尺寸 parity/契约并在收尾记录理由；重构与删除以其通过为门禁。每提交跑定向测试，每 P 收尾跑全量 CTest 与组级 ASan。每个组件只保留数值 parity 与必要的 environment；对外边界另加 consumer 与 contract；测试替身自测不计验收。

## 后果

- 下游 CPU 加速工作项（如 `P0087` 持久化线程池、`K-E6` VNNI）不再为每轮迭代支付 42 分钟至 29.4 小时的单线程 Python 参照代价，实测反馈从小时级降至分钟级。
- `P0089` 按第 4 节拆分 43 项 `golden` 并补齐 `bench/prompts/` 冻结语料后，为 `P0087`、`P0088` 及后续 SIMD/VNNI 提供统一的质量门禁输入与高速并行收尾门禁。
