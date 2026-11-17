---
id: P0074
title: 固定解码组 session 与连续单 token 前向
status: active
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

- 2026-11-14 · `80b3e71` + P0074 工作树 · Debug / Release 全目标构建通过；Release 全量 CTest 201/201；Debug 组 consumer、contract 各 1/1，日志 `scratch/p0074/ctest-release.log`、`debug-consumer.log`、`debug-contract.log`。
- 2026-11-14 · 同上 · Debug 四层合成 checkpoint：position 127 起 3 步，127,811 项逐位一致；ASan/UBSan contract 1/1、仅 C++ 子进程预载的合成对照 127,811 项一致，日志 `scratch/p0074/asan-contract.log`、`asan-synthetic-child-only.log`。

- 2026-11-14 · 同上 · `tests/block/test_decoder_group.py` 精简后单项 4/4，通过两条三步数值链、接线与文本路径检查；日志 `scratch/p0074-test_decoder_group.log`。
- 2026-11-14 · 同上 · 上限修复后 Release / ASan 合成各 127,811 项一致，日志 `scratch/p0074/synthetic-post-limit.log`、`asan-post-limit.log`。
- 2026-11-15 · `80b3e71` + P0074 工作树 · 真实 layer.20 Full Block → layer.21/22/23 Reuse Block，空历史 1 步，106,874 项逐位一致；生产响应与独立重算参照对照，报告 `scratch/p0074/real-four-layer-final.json`（version=0.1.73，dirty=true）。

## 收尾

- 验收或停止依据：实现与各项回归通过，待合入关口审阅。
- 知识处置：docs/BLOCK.md §5、§6，MODEL §4，BUILD §7。
- 剩余义务：无。
