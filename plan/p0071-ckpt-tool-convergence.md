---
id: P0071
title: 真实权重对照收敛为共享库加 5 个里程碑 spec，去掉自证式溯源
status: active
created: 2026-11-12
updated: 2026-11-12
decisions: [D0060]
followups: []
---

## 意图

按 D0060 结论 8，把 35 份 `tools/ckpt_*.py`（约 4.4 万行）、`tests/tools/` 工具测试（约 5.2 万行）与只服务中间台阶的 C++ 执行器，收敛为一个共享库加 5 个里程碑级 spec 与 `ckpt_inventory`。溯源只记 manifest 的 `version` / `git_sha` / `dirty`。保留的 5 个对照：layer.0→1 双层前向、layer.2→3 ratio-2 Full 发布到 Reuse、layer.20 ratio-1 Full Block、layer.20→21 ratio-1 Reuse Block、layer.20→24→25 Reindex/Reuse runtime 链。

## 验收

- [x] 启动关口：用户 2026-11-12 确认只保留 5 个里程碑对照与 `ckpt_inventory`、保留执行器协议不动、验收为合成冒烟加真实权重各 1 步。
- [ ] 共享库承担张量绑定、有界读取、执行器调用、逐字段位级比较与报告；5 个 spec 只声明层、张量、输入、参照调用与比较字段。
- [ ] 删除中间台阶的工具、工具测试、夹具与专用 C++ 执行器及其 CMake 注册；删除 source-only 加载器、漂移检测、身份窗口、`formal_clean`、supervisor 等自证机制。
- [ ] 每个 spec 有一个合成 checkpoint 冒烟测试（真实执行器、小尺寸），注册进 ctest，`-j 32` 下稳定通过。
- [ ] 黄金回归：5 个 spec 在真实权重上各 1 步与 C++ 逐位一致；Release ctest 除既有 ASan 预载子测试外全过；MODEL §4 与 BUILD §7 按新入口更新。

## 证据

## 收尾
