---
id: P0073
title: src/attn 只留数值语义，Block 入口的 Attention / Engram 校验收成形状检查
status: active
created: 2026-11-13
updated: 2026-11-13
decisions: [D0060]
followups: []
---

## 意图

延续 P0072 的原则收敛 `src/attn`：删除重叠/别名检测、形状/容量与计数溢出检查、参数快照、逐层预检与内部未提交/提交拆分、逐层 MXCSR 保护；保留与 `ref/` 一致的编码、有限域、认证失败等数值语义。`df::block` 5 个 step 入口只在求值前校验调用方输入的形状，失败不提交并保持调用方 MXCSR。

## 验收

- [x] 启动关口：用户 2026-11-13 选定本项，原则沿用 P0072。
- [ ] `src/attn` 与 `src/block` 不再含重叠/别名检测；attn 组件只保留数值检查，Block 入口的调用方校验只做形状与参数内容检查。
- [ ] attn 组件的 contract / consumer / sensitivity 测试删除，parity 驱动只留 `ref/` 对照、数值拒绝与 MXCSR 环境；Block 测试只留数值与边界行为。
- [ ] 黄金回归：Release 全量与 Debug `core|attn|block` ctest 全过；5 个真实权重 spec 各按默认步数逐位一致。

## 证据

## 收尾
