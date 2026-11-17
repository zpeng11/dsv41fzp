---
id: P0074
title: 固定解码组 session 与连续单 token 前向
status: completed
created: 2026-11-14
updated: 2026-11-17
decisions: [D0060]
followups: []
---

## 意图

交付 MODEL §2.5 首个解码组（layer.20→23）的连续单 token forward。专用 session 持有运行状态与工作区，顺序组合现有 Full / Reuse Block，使调用方无需管理内部存储与跨层交接。

## 验收

- [x] 启动关口：用户 2026-11-14 确认收紧后的范围、公共使用、所有权、失败失效语义与黄金回归，批准实施。
- [x] 公共使用与所有权：只读绑定四层权重，固定模型形状；session 从空历史、position 0 开始，按指定容量持有状态、共享 KV、选择与 scratch。公共入口不暴露内部计算入口或嵌套 workspace，相关旧接口按实际依赖内收；返回残差借用至下一次有效 step 开始，pre 按值返回。
- [x] 连续计算：各层消费上一层实际 BF16 residual 与 FFN pre，三个 Reuse 层消费同组 Full 的共享材料，各层状态跨步维护。
- [x] 失败语义：执行前输入拒绝与容量用尽不损坏仍有效的 session；求值中运行失败不交付有效结果并使 session 失效，后续 step 拒绝。不支持组级回滚、失败层续跑或透明重试。
- [x] 组合正确性：薄 ref 组合已有 Full / Reuse Block；小尺寸至少三步逐位 parity，私有预填覆盖窗口滚动；一份公共入口消费测试，覆盖所有权、输入拒绝后可继续与运行失败后失效。
- [x] 黄金回归：就地升级 `ratio1_reuse_block` spec 为真实四层链，至少一步逐位对照；Release 全量 CTest、Debug 组相关测试及组级 ASan/UBSan 小尺寸与合成冒烟通过。其他 spec 保留，按实际共享数值影响面选择离线回归。

## 证据

- 2026-11-17 · `b30e6f4` 干净提交 · `ctest --preset cpu-debug -j 24`、`ctest --preset cpu-release -j 24` · 各 201/201；日志 `scratch/p0074/delivery-20261117/ctest-{debug,release}-clean.log`。
- 2026-11-17 · `b30e6f4` 对应实现 · `LD_PRELOAD=$(g++ -print-file-name=libasan.so) ctest --preset cpu-asan-core -R '^block\.decoder_group\.(consumer|contract)$' -j 2` · 2/2；日志 `scratch/p0074/delivery-20261117/asan-group.log`。
- 2026-11-17 · `29b6643` 对应实现 · `tests/tools/test_ckpt_spec.py --spec ratio1_reuse_block --exe <Debug> --exe <Release> --exe <ASan 包装器>` · position 127 起三步，共 383,433 项逐位一致；截断 seed 在 ASan 下以协议错误拒绝；日志 `scratch/p0074/delivery-20261117/seed-fix-synthetic-three-configs.log`、`truncated-seed-after.stderr`。
- 2026-11-17 · `29b6643` 干净提交 · `scratch/p0074/delivery-20261117/replay_real.py` · 真实四层空历史一步重放，对照已保存独立 ref 结果 106,874 项逐位一致，响应字节相同；报告同目录 `real-four-layer-clean.json`（version=0.1.73，dirty=false）。
- 2026-11-17 · `29b6643` 干净提交 · Debug / Release 全目标构建与构建、工具定向 CTest 各 9/9，`tools/check_repo.py --range main..HEAD --strict` E=0 W=0 I=0；日志 `scratch/p0074/delivery-20261117/final-{debug,release}-baseline.log`。

## 收尾

- 验收或停止依据：验收成立，用户 2026-11-17 已审议同意并指示交付；数值实现全量回归通过，私有 seed 长度检查前置后定向复验通过；合入版本 0.1.74。
- 知识处置：docs/BLOCK.md §5、§6，MODEL §4，BUILD §7。
- 剩余义务：无。
