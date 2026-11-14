---
id: P0070
title: 现有验证门禁可靠：历史证据按提交解析，编译选项自动覆盖
status: completed
created: 2026-11-12
updated: 2026-11-14
decisions: [D0060]
followups: []
---

## 意图

让现有验证门禁支持持续精简：历史 Oracle / Bench 引用按所属提交解析，编译选项检查覆盖所有实际编译的生产与测试源码。已有工具、测试和入口的删除不制造历史误报，新增目标自动接受检查。

## 验收

- [x] 启动关口：用户 2026-11-14 批准调整范围并实施。
- [x] `check_repo` 按被审计提交验证 Oracle / Bench 引用；后续删除或改名不影响合法历史引用，仅工作树存在的路径不能充当提交证据。
- [x] 编译选项按实际 compilation entry 分类检查，无逐目标覆盖表；保留现有数值、sanitizer、FMA 与异常支持策略，未知类别、无法解析的命令与空数据库检查失败。
- [x] 两个检查器的正反回归通过；编译选项检查在 all / quant / core 三个 scope 下通过，历史审计 `--audit --strict` 通过。
- [x] 黄金回归：Release 全量 CTest（含五个合成 checkpoint 冒烟）通过；更新 BUILD 检查入口与 README 导航。

## 证据

- 2026-11-14 · `bb662e2` 干净提交 · 构建与工具 CTest 10/10，含 `tests/tools/test_check_repo.py` 84 项、`test_check_compile_flags.py` 8 项；日志 `scratch/p0070/ctest-premerge-clean.log`。
- 2026-11-14 · `bb662e2` · 三个 scope 编译检查全过，实际编译条目 all 123、quant 23、core 101；分支范围审计 E=0 W=0 I=0，全历史审计 E=0 W=0 I=154，日志 `scratch/p0070/audit-premerge-clean.log`。
- 2026-11-14 · `31bbf5c` + 实现工作树 · Release `ctest -j 32` 204/204，含五个合成 checkpoint 冒烟；日志 `scratch/p0070/ctest-release.log`。

## 收尾

- 验收或停止依据：验收成立，用户 2026-11-14 审议通过；`Merge P0070` 合入，VERSION 0.1.72 → 0.1.73。
- 知识处置：docs/BUILD.md §3、§7；README 导航。
- 剩余义务：无。
