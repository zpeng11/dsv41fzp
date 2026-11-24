---
id: P0078
title: 模型级连续单 token 前向与 logits
status: completed
created: 2026-11-24
updated: 2026-11-24
decisions: [D0060, D0061]
followups: []
---

## 意图

把编码器与解码器 session 接成从 token id 到 FP32 logits / 贪心 token 的单序列连续前向，建立模型级参照与生产入口。调用方继续提供两处 Engram 的当步行材料，沿用 [BLOCK §3](../docs/BLOCK.md#3-engram-消费)。层布局、mHC 与首末流程见 [MODEL §2.5、§2.8](../docs/MODEL.md#25-csa2--compressed-sparse-attention-2)。

## 验收

- [x] 公共模型 session 从空历史、position 0 开始。每步执行 embedding → mHC 残差扩展与初始 one-hot pre → 编码器 → 解码器 → 最终 hc_pre / RMSNorm → FP32 head，返回完整 logits 与确定性贪心 token（同分取最小 id）。编码器的实际 residual/pre 进入解码器，由解码器首层生成自身共享 KV；每个新 token 重新初始化首 pre。
- [x] 复用两个层组的状态、工作区与权重借用契约，模型统一管理位置和有效性。求值前输入拒绝与容量耗尽保持会话可用，运行失败使整个模型 session 失效。新增输入在公共边界校验，既有校验由所属层组承担；内部组合使用 debug 断言与既定数值失败检测。
- [x] 新增首尾数值计算先以独立精确期望验证 ref，再由薄模型 ref 组合已验证层组。小尺寸完整模型从空历史连续 2 步，对照 embedding、编码器→解码器 residual/pre、末层 residual/pre、最终折叠与 norm、完整 logits / 贪心 token 和模型位置。逐层历史、pending 与窗口滚动继续由现有层组测试覆盖。
- [x] 公共模型入口保留一组 consumer 与一组 contract，聚焦 token 输入、容量、连续调用与模型级失败后状态；必要环境用例覆盖新增首尾计算。数值计算为一组 parity，复用现有驱动与私有测试接缝。
- [x] 真实权重黄金使用共享工具新增 `model_io` spec：代表 embedding 行、最终 hc_pre / norm，以及固定 128 个分散 head 行（含词表首尾），以人工有限 residual/pre 做单步逐位对照，调用同一生产首尾计算核。完整 logits 与贪心选择由小词表模型 parity 覆盖。真实权重执行 Release 一次，报告含版本、SHA、dirty 与墙钟。
- [x] 黄金集合为新增 `^block\.model_(io|forward)(\.|$)` 测试与 `python3 tools/ckpt_check.py model_io --checkpoint <snapshot> --exe <ckpt exec> --steps 1`。每提交运行改动组件及直接下游定向 case 和 `check_repo --range`；收尾 Debug/Release 全量 CTest 各一次、`cpu-asan-core` 下本 P 组级 ASan/UBSan、受影响真实权重 spec。模型长测登记 `golden`，随全量执行；领域知识更新到 BLOCK §5–6、MODEL §4、BUILD §7。

### 门禁预算

沿 D0061 分层执行；全量已含的黄金直接计入收尾证据。以下为 ENV-A 测试执行墙钟，新增部分为排期估算，首次运行记录实测；构建单列。

| 门禁 | 大致代价 |
| --- | --- |
| 每提交定向 case + 仓库检查 | 目标 <2 分钟；完整模型链按集成影响定向运行 |
| 新增两步模型 parity | 约 17–25 分钟 / 配置，纳入 `golden` 与全量 |
| 收尾 Debug / Release 全量，各一次 | 现有约 35 / 32 分钟（`-j24`）；新增后各预留 35–50 分钟 |
| 本 P 模型组级 ASan/UBSan | 预留 30–60 分钟 |
| `model_io` 真实首尾单步，Release | 预留 5–20 分钟 |

顺序收尾预留约 2–3 小时，模型 parity 已计入全量。历史基线为 P0077 的 `0.1.76+dirty`；成本来源与估算口径见 `scratch/p0078-draft/gate-budget.md`。

## 证据

实现提交 `9ac5cfa`；验收使用其对应工作树 `0.1.77+dirty`，原始 manifest 基线 `1b26b4a` 保留。572 个源码文件逐字节对应见 `scratch/p0078-validation/committed-source-match.json`；日志均在同目录。

- 2026-11-24 · `9ac5cfa` 同源工作树 · 三配置构建及模型首尾/参照/合成 checkpoint 定向 CTest · Debug/Release/ASan 各 4/4。
- 2026-11-24 · `9ac5cfa` 同源工作树 · `ctest --test-dir build/<cpu-debug|cpu-release> -j24 --output-on-failure --no-tests=error` · 各 215/215，Debug 1893.81 s / Release 1912.55 s；`ctest-{debug,release}-all.log`。
- 2026-11-24 · `9ac5cfa` 同源工作树 · `ctest --test-dir build/cpu-asan-core -R '^block\.model_(io|forward)(\.|$)' -j4 --output-on-failure --no-tests=error` · 7/7，1792.96 s；`ctest-asan-model-group.log`。
- 2026-11-24 · `9ac5cfa` 同源工作树 · `python3 -I tools/ckpt_check.py model_io --checkpoint <BUILD §7.7 快照> --exe build/cpu-release/tests/block/df_model_io_ckpt_exec --steps 1 --report scratch/p0078-validation/real-model-io.json` · 71,808 元素一致，5.5 s；报告保留 128 个 head 行与子集贪心范围。
- 2026-11-24 · `9ac5cfa` 同源工作树 · `ctest --test-dir build/cpu-asan-core -R '^core\.compile_flags$' --output-on-failure --no-tests=error`、`python3 tools/check_repo.py --strict`、`git diff --check` · 通过；`python3 -I scratch/p0078-validation/summarize_gates.py` 汇总门禁与源码一致性。

- 2026-11-24 · `9ac5cfa` / 收尾工作树 · `precommit-directed-release.log`、`closeout-commit-directed.log` 与 `python3 tools/check_repo.py --range main..HEAD --strict` · 定向 10/10、收尾 5/5，E=0/W=0。

## 收尾

- 验收或停止依据：六项验收与代码审阅通过，2026-11-24 用户批准提交与合入；完整模型两步 parity 实测 Release 138.75 s / Debug 229.17 s，已计入全量。
- 知识处置：BLOCK §5–6、MODEL §4、BUILD §7。tests/src 超出提示预算：完整模型描述符绑定、首尾独立期望与公共失败协议承担固定测试成本。
- 剩余义务：无。
