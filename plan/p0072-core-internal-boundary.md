---
id: P0072
title: 试点内部边界收敛：src/core 只留数值语义，结构性防御收归 df::block 入口
status: active
created: 2026-11-12
updated: 2026-11-12
decisions: [D0060]
followups: []
---

## 意图

按 D0060 结论 7，在 `src/core`（router、routed MoE、完整 MoE、FFN 子层、mHC/RMSNorm、注意力投影、BF16 分组收缩、RoPE）试点删除结构性防御：形状/容量/重叠检测、参数快照、逐层预检、内部未提交/提交拆分与逐层 MXCSR 保护。数值域语义（与 `ref/` 一致的非有限拒绝等）保留。对外边界只有 `df::block` 的 5 个 step 入口。试点结束后按实测删减量与回归稳定性决定 attn / block / quant 的推进方式。

## 验收

- [x] 启动关口：用户 2026-11-12 确认保留数值域检查、对外边界只在 `df::block` 5 个入口、先试点 `src/core`、内部入口的 contract / consumer / sensitivity 测试全删且 parity 驱动只留对 `ref/` 的对照。
- [ ] `src/core` 不再包含结构性防御；调用 core 的 attn / block 代码不再依赖已删的 core 预检接口，`df::block` 入口仍在求值前校验调用方输入、失败不提交。
- [ ] core 组件的 contract / consumer / sensitivity 测试删除，parity 驱动去掉拒绝类 suite。
- [ ] 黄金回归：core 组件对 `ref/` 的 parity、Block 级 parity 与 contract、5 个合成冒烟、Release ctest 全过；`ratio1_full_block` 真实权重 1 步逐位一致。

## 证据

## 收尾
