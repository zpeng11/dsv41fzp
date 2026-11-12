---
id: P0071
title: 真实权重对照收敛为共享库加 5 个里程碑 spec，去掉自证式溯源
status: completed
created: 2026-11-12
updated: 2026-11-12
decisions: [D0060]
followups: []
---

## 意图

按 D0060 结论 8，把 35 份 `tools/ckpt_*.py`（约 4.4 万行）、`tests/tools/` 工具测试（约 5.2 万行）与只服务中间台阶的 C++ 执行器，收敛为一个共享库加 5 个里程碑级 spec 与 `ckpt_inventory`。溯源只记 manifest 的 `version` / `git_sha` / `dirty`。保留的 5 个对照：layer.0→1 双层前向、layer.2→3 ratio-2 Full 发布到 Reuse、layer.20 ratio-1 Full Block、layer.20→21 ratio-1 Reuse Block、layer.20→24→25 Reindex/Reuse runtime 链。

## 验收

- [x] 启动关口：用户 2026-11-12 确认只保留 5 个里程碑对照与 `ckpt_inventory`、保留执行器协议不动、验收为合成冒烟加真实权重各 1 步。
- [x] 共享库承担张量绑定、有界读取、执行器调用、逐字段位级比较与报告；5 个 spec 只声明层、张量、输入、参照调用与比较字段。
- [x] 删除中间台阶的工具、工具测试、夹具与专用 C++ 执行器及其 CMake 注册；删除 source-only 加载器、漂移检测、身份窗口、`formal_clean`、supervisor 等自证机制。
- [x] 每个 spec 有一个合成 checkpoint 冒烟测试（真实执行器、小尺寸），注册进 ctest，`-j 32` 下稳定通过。
- [x] 黄金回归：5 个 spec 在真实权重上各 1 步与 C++ 逐位一致；Release ctest 除既有 ASan 预载子测试外全过；MODEL §4 与 BUILD §7 按新入口更新。

## 证据

- 2026-11-12 · `34e7151` `791c6e6` · `tools/ckpt_lib.py` + 5 个 spec + 合成生成器与冒烟驱动，合计 1,986 行；`0dbb4c5` 删除旧工具 39 个、工具测试与夹具 46 个、中间台阶执行器 25 个，分支净变化 +1,998 / −118,888 行。
- 2026-11-12 · `0dbb4c5` · `ctest -R '\.ckpt$'` · 5 个合成冒烟全过（2.3～81 s，旧同名测试最长约 1,170 s）；篡改负控（换权重行、改一位期望）均报 mismatch。
- 2026-11-12 · `0dbb4c5` · `ctest --preset cpu-release -j 32` · 333/334，并发下无身份类失败；`bb.version` 因构建后再提交导致嵌入 sha 落后，重建后通过。
- 2026-11-12 · `0dbb4c5` 干净 worktree、Release 执行器 · `tools/ckpt_check.py`，真实权重 · `ratio1_runtime_chain` 1 步 18,801 项、`ratio1_full_block` 1 步 64,216 项、`ratio1_reuse_block` 1 步 28,010 项、`ratio2_full_reuse` 5 步 671,939 项、`two_layer_forward` 1 步 85,008 项，全部逐位一致，`dirty=false`；报告在 `scratch/p0071/real/`。

- 2026-11-12 · 合并提交 `Merge P0071` · 用户批准合入，VERSION 0.1.69 → 0.1.70。

## 收尾

- 验收或停止依据：五项验收成立，证据见上；用户 2026-11-12 批准合入。有意不再保留：组件级失败定位、`--hash-ids` 自定义、按执行器传环境变量（ASan 执行器真实对照）、可选 `gate.bias_vl`、两侧相同非有限值的额外筛查。
- 知识处置：真实权重对照入口与成本在 BUILD §7.7，覆盖在 MODEL §4，共享库约定在 `tools/ckpt_lib.py` 文件头。
- 剩余义务：无。原 P0070 的 ASan 预载子测试随旧工具测试删除，P0070 只剩编译选项检查器缺口。
