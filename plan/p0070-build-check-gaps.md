---
id: P0070
title: 补齐编译选项检查器的目标覆盖，修复 ASan 预载隔离子测试
status: draft
created: 2026-11-12
updated: 2026-11-12
decisions: []
followups: []
---

## 意图

P0069 回归中发现两项既有问题：`tests/cpu/build_baseline/check_compile_flags.py` 按显式目标表核对编译选项，表里没有 ratio-1 Reuse runtime 之后新增的目标（例如 `df_ratio1_reuse_attention_runtime_*`、各子层与 `df_ratio1_block*`），这些目标的编译选项目前没有机械检查；`block.ratio1_block.ckpt` 的子测试 `test_asan_is_scoped_to_marked_child_and_weak_env_overridden` 在 `main` 上失败（`'io' != 'argument'`），疑与 ENV-A 的 `/etc/ld.so.preload` 抢占 libasan 顺序有关。完成后两项检查重新可信。

## 验收

- [ ] 启动关口：用户确认范围。
- [ ] 编译选项检查器覆盖全部生产与测试执行器目标，新增目标不再需要手工补表（或缺表时检查失败）。
- [ ] 查明 ASan 子测试失败的原因并修复测试或环境处理，失败原因写进证据。
- [ ] 黄金回归：`ctest --preset cpu-release` 全过；`ctest -R compile_flags` 在 all / quant / core 三个 scope 下通过。

## 证据

## 收尾
