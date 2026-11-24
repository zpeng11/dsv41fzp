---
id: P0079
title: 连续 token 自动选择并供给两层 Engram 行材料
status: active
created: 2026-11-24
updated: 2026-11-24
decisions: [D0037, D0060, D0061]
followups: []
---

## 意图

给定连续 token id，自动维护哈希历史，按需读取层 1、14 的 Engram 行，交付可直接用于现有消费入口的 `EngramRows`。补齐模型前向目前由调用方手工准备的行材料，作为真实权重 runner 的下一块能力。

## 验收

- [x] 按 [MODEL §2.6](../docs/MODEL.md#26-engram-条件记忆层-114k-g1-规格) 离线生成 `token_map / multipliers / primes`；三表与官方规则逐位一致，工件记录 tokenizer、配置、生成工具版本与内容哈希。生成物存于构建或工件目录。
- [x] Python 慢参照先以独立期望验收，C++ 选行对照该参照。连续单 token 覆盖序列起点、同类 token、pad 与 DEAD 阻断，保持两层列序及历史推进一致。
- [x] 调用方侧供行器从真实 checkpoint 按选中行号读取原始码与 scale，产出两层 `EngramRows`，按 [BLOCK §3](../docs/BLOCK.md#3-engram-消费) 接入现有 `engram_consume`。小尺寸组合核对正式消费结果；读取失败时历史保持可重试。
- [x] 黄金回归：小尺寸选行/供行 parity 与消费组合，加真实 checkpoint 固定 5-token 序列的两层行号、原始行字节及 BF16 反量化逐位对照。真实检查复用 `ckpt_lib`，新增一份 `engram_lookup` spec，仅读选中行。
- [ ] 收尾完成 Debug/Release 全量 CTest、Engram 选行/供行与消费组 ASan，以及 `check_repo --range ... --strict`。当前能力与复现入口同步至 STATUS、MODEL §4、BLOCK §3 和 BUILD §7。

## 门禁与代价

按 D0061 §4 分层执行，数值影响面止于新选行/供行路径；`engram_consume` 的显式行输入与计算公式保持原样。

| 时点 | 执行集合 | 大致代价 |
| --- | --- | --- |
| 每实现提交 | 新路径一组 parity、必要的公共 consumer/contract，及现有消费小尺寸 parity；仓库增量检查 | 目标 <2 分钟；Debug 定向 7/7 实测 6.97 s |
| 三表生成器或输入变更 | 完整三表与官方规则核对一次，普通测试使用定向向量 | 完整核对 11/11 实测约 1.9 s；依赖准备另计 |
| 本项真实黄金回归 | Release 执行器，5 token × 两层全部选中行；核对码、scale 与反量化 | 实测 0.6 s；行载荷合计 63,360 B〔按 MODEL §2.1/§2.6 计算〕，另读元数据与三表 |
| P 收尾 | Debug/Release 全量各一次，相关 Engram 组 ASan；黄金回归结果按同一源码复用 | 全量实测各约 32 分钟；本项两配置同时运行、各 `-j32`，墙钟约 32 分钟。ASan 供行 7.47 s、消费 6.83 s，构建另计 |

本项实测为 ENV-A、引擎 `0.1.78+dirty`、`1fdb4c8`，源码哈希与全部结果见 `scratch/p0079-validation/{source-manifest,validation-summary}.json`。Debug 全量 1926.86 s、Release 1911.13 s，各 220/220；两配置各 `-j32` 同时运行。原按历史两次全量顺序安排的 65–75 分钟预算改按本轮并发实测记录。

已有多层真实 spec 按 D0061 的受影响原则触发：消费数值或既有 spec 的供行入口发生变化时执行对应 spec。内部接缝复用 parity，公共边界保留 consumer/contract；长用例沿用 `golden` 标签及定向选例。

## 证据

- 2026-11-24 · `1fdb4c8+dirty` · `test_engram_lookup_reference.py`、`test_engram_tables.py --official` · 10/10、11/11；三表工件与官方一致。
- 2026-11-24 · `1fdb4c8+dirty` · `test_engram_lookup.py --suite parity`（Debug/Release/ASan 共享参照）· 2/2，8.64 s；Debug 定向 CTest 7/7。
- 2026-11-24 · `1fdb4c8+dirty` · `ckpt_check.py engram_lookup --steps 5`（Release）· 125040 项，0.6 s，63360 B；`scratch/p0079-validation/real-engram-lookup.json`。
- 2026-11-24 · `1fdb4c8+dirty` · 选行/供行组 ASan CTest、消费 `--suite all`、编译选项 · 4/4、8/8、1/1；`scratch/p0079-validation/`。
- 2026-11-24 · `1fdb4c8+dirty` · Debug/Release 全量 CTest 各 `-j32` · 各 220/220；`scratch/p0079-validation/ctest-{debug,release}-all.log`。
- 2026-11-24 · `1fdb4c8+dirty` · 最终 Release 定向 CTest、`check_repo --strict`、`git diff --check` · 7/7，6.65 s；E=0/W=0，补丁格式通过。

## 收尾

- 验收或停止依据：数值、真实行、全量 CTest 与相关组 ASan 通过，代码审阅无待修项；待提交范围检查及合入评审。
- 知识处置：MODEL §2.6/§4、BLOCK §3、BUILD §7。
- 剩余义务：收尾填写。
