---
id: P0075
title: 治理 v2 的机检与门禁落地
status: completed
created: 2026-11-16
updated: 2026-11-16
decisions: [D0061]
followups: []
---

## 意图

按 D0061 收窄 `Oracle:` 义务、加入单 P 预算提示、给长测试打 `golden` 标签并提供 fast test preset，使每提交门禁与合入门禁分离。

## 验收

- [x] `tools/check_repo.py` 的 `Oracle:` 义务只覆盖 `src/kernels/`、`src/quant/`、`include/df/quant/`；测试覆盖收窄两侧。
- [x] 合入提交输出单 P 预算 I：docs 净增 >2,000 字符或 tests 净增行数 >1.5× src 净增行数；测试覆盖两条提示。
- [x] `tests/` 各 `CMakeLists.txt` 在注册处给实测 >60 s 的测试打 `golden`；`CMakePresets.json` 提供排除该标签的 fast preset。
- [x] `docs/BUILD.md` §3、§7 登记 fast preset、标签与全量门禁的分工。
- [x] 黄金回归：`tools.check_repo` 通过；`ctest --preset cpu-release-fast` 与全量 `ctest --preset cpu-release` 通过。

## 证据

- 2026-11-16 · `8e0017e` · `python3 tests/tools/test_check_repo.py` · 86/86
- 2026-11-16 · `8e0017e` · `python3 tools/check_repo.py --range 024ff6a..8e0017e --strict` · E=0 W=0
- 2026-11-16 · `8e0017e` · `ctest --preset cpu-release-fast -j 16` · 173/173，137s
- 2026-11-16 · `8e0017e` · 重建版本头后 `ctest --preset cpu-release -j 16` · 204/204，791s；`golden` 31 项

## 收尾

- 验收或停止依据：五项验收全部通过；fast 173 项、全量 204 项。
- 知识处置：`docs/BUILD.md` §3、§7。
- 剩余义务：无。
