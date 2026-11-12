---
id: P0068
title: 按 D0060 落地治理：新 P 模板、STATUS 上限与 check_repo 新规则
status: completed
created: 2026-11-12
updated: 2026-11-12
decisions: [D0060]
followups: []
---

## 意图

让 D0060 结论 4、5、9、10 可机械执行：新 P 按精简模板书写并受字符上限约束，STATUS 受上限约束，旧 P 冻结且不阻碍 docs 按领域合并。

## 验收

- [x] `plan/TEMPLATE.md` 换为 意图 / 验收 / 证据 / 收尾 结构，front matter 去掉 `knowledge` / `docs` / `bench`。
- [x] `check_repo`：新 schema P 超 4000 字符、STATUS 超 3000 字符为 E；新 schema P 带旧字段为 E；终态旧 schema P 的 `docs` 引用不要求文件存在；docs 新建页与合入净增字符为 I。
- [x] 黄金回归：`python3 tests/tools/test_check_repo.py` 全过，`python3 tools/check_repo.py --audit --strict` E=0 W=0。

## 证据

- 2026-11-12 · 分支 `p0068-governance-landing` · `python3 tests/tools/test_check_repo.py` · 80/80 通过（新增 `GovernanceResetTests` 9 项）。
- 2026-11-12 · 同上 · `python3 tools/check_repo.py --audit --strict` · E=0 W=0 I=143；I 为历史 docs 新建页 76 条与合入净增字符 67 条，最近六次合入各增 1.9～3.3 万字符。

- 2026-11-12 · 合并提交 `Merge P0068` · 用户批准合入，VERSION 0.1.67 → 0.1.68。

## 收尾

- 验收或停止依据：三项验收成立，证据见上；用户 2026-11-12 批准合入。
- 知识处置：无：规则与上限落在 AGENTS.md、`plan/TEMPLATE.md` 与 `tools/check_repo.py` 文件头，理由在 D0060，没有 docs 增量。
- 剩余义务：无。
