---
id: P0072
title: 试点内部边界收敛：src/core 只留数值语义，结构性防御收归 df::block 入口
status: completed
created: 2026-11-12
updated: 2026-11-12
decisions: [D0060]
followups: []
---

## 意图

按 D0060 结论 7，在 `src/core`（router、routed MoE、完整 MoE、FFN 子层、mHC/RMSNorm、注意力投影、BF16 分组收缩、RoPE）试点删除结构性防御：形状/容量/重叠检测、参数快照、逐层预检、内部未提交/提交拆分与逐层 MXCSR 保护。数值域语义（与 `ref/` 一致的非有限拒绝等）保留。对外边界只有 `df::block` 的 5 个 step 入口。试点结束后按实测删减量与回归稳定性决定 attn / block / quant 的推进方式。

## 验收

- [x] 启动关口：用户 2026-11-12 确认保留数值域检查、对外边界只在 `df::block` 5 个入口、先试点 `src/core`、内部入口的 contract / consumer / sensitivity 测试全删且 parity 驱动只留对 `ref/` 的对照。
- [x] `src/core` 不再包含结构性防御；调用 core 的 attn / block 代码不再依赖已删的 core 预检接口，`df::block` 入口仍在求值前校验调用方输入、失败不提交。
- [x] core 组件的 contract / consumer / sensitivity 测试删除，parity 驱动去掉拒绝类 suite。
- [x] 黄金回归：core 组件对 `ref/` 的 parity、Block 级 parity 与 contract、5 个合成冒烟、Release ctest 全过；`ratio1_full_block` 真实权重 1 步逐位一致。

## 证据

- 2026-11-12 · `a374aba` `6c71a71` `a63d711` · FFN 链、mHC/RMSNorm、投影/BF16 分组/RoPE 三组提交；分支相对 main +1,364 / −16,654 行，其中 `src/core` −2,311 / +351（5,374 → 约 3,400 行），`src/block` −347 / +114，`src/attn` −39 / +5，`tests` −13,923 / +854。
- 2026-11-12 · 同上 · Debug（assert 生效）`ctest -R 'core\.|attn\.|block\.'` 240/240；Release 全量 `ctest -j 32` 303/304，唯一失败 `bb.version` 为运行中改 docs 致工作树 dirty，提交后重建通过。
- 2026-11-12 · `a63d711` 干净 worktree · `tools/ckpt_check.py ratio1_full_block --steps 1` · 64,216 项逐位一致（与 P0071 同数），2,600 s，峰值 RSS 12.7 GiB，`dirty=false`。
- Block 入口的调用方输入校验：FFN 部分改为 `validate_ffn_shapes` 与 `validate_ffn_parameter_contents`，Attention / Engram 部分仍走 attn 预检（含 attn 自身的重叠检测），留待 attn / block 工作项。

- 2026-11-13 · 合并提交 `Merge P0072` · 用户批准合入，VERSION 0.1.70 → 0.1.71。

## 收尾

- 验收或停止依据：四项验收成立，证据见上；用户 2026-11-13 批准合入，并决定下一步收敛 `src/attn`。
- 知识处置：BUILD §7 登记 `src/core` 组件只保留 parity 与 environment suite；数值契约未变，FFN / BLOCK / ATTENTION 页不需改动。
- 剩余义务：无。Block 入口 Attention / Engram 部分的输入校验与 attn 自身的结构性防御由下一个工作项处理。
