---
id: P0073
title: src/attn 只留数值语义，Block 入口的 Attention / Engram 校验收成形状检查
status: completed
created: 2026-11-13
updated: 2026-11-13
decisions: [D0060]
followups: []
---

## 意图

延续 P0072 的原则收敛 `src/attn`：删除重叠/别名检测、形状/容量与计数溢出检查、参数快照、逐层预检与内部未提交/提交拆分、逐层 MXCSR 保护；保留与 `ref/` 一致的编码、有限域、认证失败等数值语义。`df::block` 5 个 step 入口只在求值前校验调用方输入的形状，失败不提交并保持调用方 MXCSR。

## 验收

- [x] 启动关口：用户 2026-11-13 选定本项，原则沿用 P0072。
- [x] `src/attn` 与 `src/block` 不再含重叠/别名检测；attn 组件只保留数值检查，Block 入口的调用方校验只做形状与参数内容检查。
- [x] attn 组件的 contract / consumer / sensitivity 测试删除，parity 驱动只留 `ref/` 对照、数值拒绝与 MXCSR 环境；Block 测试只留数值与边界行为。
- [x] 黄金回归：Release 全量与 Debug `core|attn|block` ctest 全过；5 个真实权重 spec 各按默认步数逐位一致。

## 证据

- 2026-11-13 · `41ff51f` `b4236d1` `5f50761` `6adc98f` `c31e74d` `258ba72` `3c5bd9a` · 六批提交；分支相对 `main` 202 文件 +6,198 / −80,442，`src`+`include` +1,962 / −7,393，`tests` +4,233 / −73,046。
- 2026-11-13 · `376da45` 干净 worktree · Release `ctest -j 32` 203/203（788.8 s）；Debug `ctest -R 'core\.|attn\.|block\.' -j 16` 139/139（1,633.0 s）。
- 2026-11-13 · `376da45` 干净 worktree · `tools/check_repo.py --range main..HEAD --strict` E=0 W=0 I=0。
- 2026-11-13 · `376da45` 干净 worktree · `tools/ckpt_check.py` 5 spec：`two_layer_forward` 1 步 85,008 项、`ratio2_full_reuse` 5 步 671,939 项、`ratio1_full_block` 1 步 64,216 项、`ratio1_reuse_block` 1 步 28,010 项、`ratio1_runtime_chain` 1 步 18,801 项，全部逐位一致，`dirty=false`；报告在 `scratch/p0073/real/`。

## 收尾

- 验收或停止依据：四项验收成立，证据见上；用户 2026-11-13 指示收口合入。
- 知识处置：`docs/BUILD.md` §7 登记 attn 测试集合与 Block 保留契约；数值契约未变，MODEL / ATTENTION / BLOCK 不需改动。
- 剩余义务：无。
