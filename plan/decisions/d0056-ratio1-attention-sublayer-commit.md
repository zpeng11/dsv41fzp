---
id: D0056
title: ratio-1 Full 残差子层复用既有状态与暂存，延后到 hc_post 成功后统一交付
status: accepted
created: 2026-11-04
updated: 2026-11-04
replaces: []
superseded-by: []
---

## 背景与问题

[P0064](../p0064-ratio1-attention-sublayer-closure.md) 草案已获用户审议，进入契约阶段。Full runtime 只接收 attn_norm 后输入，当前 C++ 公共入口在 attention 完成后即提交状态；若直接串接残差回写，后段失败会留下已推进状态。新增规则唯一归 [RATIO1_ATTENTION_SUBLAYER](../../docs/RATIO1_ATTENTION_SUBLAYER.md)，本页只留取舍。

## 决策驱动

- 沿 D0035 建立与 FFN 对等的残差半层，不把完整 Block、多个模式或共享调度引入同项。
- 新增责任是上游 pre、normalized 同源接线及子层失败边界，旧算术、状态字段和发布语义不应改变。
- 既有 runtime 已有新行与 Full 四类结果暂存；hc_post 也有计算完成后才写正式输出的保证，无需为组合再复制整条历史或最终残差。
- 按 D0011，接口/规则归差异契约，覆盖归 MODEL，验收归 P；观测只保留新增接缝，不复制旧完整 trace。

## 备选方案

- **直接调用 C++ 公共 runtime，再做 hc_post**：状态先提交，不能满足后段失败保护，不选。
- **复制全部历史后调用，或提前提交后撤销**：增加历史副本或回滚状态，扩大存储与失败责任，不选。
- **另造子层 state、冗余 hidden/current/final residual 暂存或完整聚合 trace**：既有存储可承载求值，新增类型与复制不是本项所需，不选。
- **最小私有求值/提交接缝、复用旧状态与暂存、末端整体交付**：推荐。Python 组合旧不可变 runtime 普通结果，C++ 只在 hc_post 完成后推进状态；公开边界不暴露未提交阶段。

## 结论

2026-11-04 用户审议同意本决策与差异契约并要求继续实现，采用最后一项，进入独立 Python 组合参照阶段。接口及存储规则只见新契约；仅新增 collapsed、normalized、attention hidden 三个同次 BF16 接缝观测，定位新包装而不重建组件内部轨迹。公开共享材料保留 current KV 与既有 selection，不将内部 hidden 再作为正式结果；Reuse 用正式选择字段构造既有消费者描述符，不伪造旧 Full 结果或扩充适配 API。

## 后果

- 不取代 D0035/D0053，不修改旧 oracle、公开 runtime 语义、消费域、量化格式或认证预算；必要生产私有提取须补实际受影响直接回归。
- 新入口归 attention 域，固定 layer.20 仅作真实权重验证切片，不形成逐层包装或未来 Block 框架；不承诺跨调用/跨层事务。
- 契约与本决策获审后才进入独立组合参照；参照、生产、真实权重及最终知识充分性继续保留 P0064 人工关口，MODEL/BUILD 仅在实际交付后登记。
