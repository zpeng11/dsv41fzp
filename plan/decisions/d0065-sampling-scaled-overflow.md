---
id: D0065
title: 确定性采样的 FP64 缩放溢出分支
status: accepted
created: 2026-12-03
updated: 2026-12-03
replaces: [D0064]
superseded-by: []
---

## 背景与问题

[D0064](d0064-runner-serving-protocol.md) §2 接受有限正 `temperature`。有限 FP32 logits 精确拓宽至 FP64 后除以极小温度可能溢出，随后 softmax 的 `inf - inf` 产生 NaN，使采样偏离最大值及其并列概率。

## 决策驱动

- 正常有限缩放路径保留既有逐 token 结果、排序与 RNG 消费。
- 极小温度下唯一最大值获得全部概率，并列最大值仍按 `top_k`、`top_p` 与种子随机采样。
- 复用后置采样层及独立 Python oracle，前置条件与模型数值路径保持不变。

## 备选方案

- 所有输入统一先减原始最大值再缩放：改变正常有限路径的 FP64 舍入顺序。
- 缩放溢出直接返回贪心 token：丢失并列最大值的随机分布与一次 RNG 推进。
- 仅缩放非有限时切换原始 logits 中心化：采纳，保留正常路径与随机采样契约。

## 结论

除下述 §2 缩放溢出分支外，D0064 全部契约继续适用；本决策整体继承并取代 D0064。

1. `temperature == 0.0` 或 `top_k == 1` 仍直接返回 `greedy_token`，不消费 RNG。
2. 有限 FP32 logits 精确拓宽至 FP64 并除以 `temperature`；若全部缩放结果有限，既有算术、排序、`top_k`、softmax、`top_p` 与 SplitMix64 抽样流程完全不变。
3. 任一缩放结果非有限时，从原始有限 FP32 logits 重新精确拓宽，按原始 logit 降序、同分 token id 升序排序，再应用 `top_k`。令保留候选最大原始值为 `max_raw`，权重为 `exp((logit - max_raw) / temperature)`；负差缩放为 `-inf` 时对应零权重，最大并列的权重均为 1。
4. 沿用包含跨越点的 `top_p` 核截断与抽样。每个非贪心选择恰好推进一次 SplitMix64，即使截断后只剩一个候选；并列最大值不直接退化为贪心。

## 后果

[P0088](../p0088-runner-serving-loop.md) 通过 `tests/artifact/test_sampler.py` 与 `sampler_exec.cpp` 的 `artifact.sampler.parity` 对照 `test_model_serve_stdio.py::ref_sample`，并用固定预期序列约束唯一最大值、正负溢出、并列最大值、核截断、连续 seed 推进、正常路径及贪心状态不变。既有 stdio/CLI 消费测试继续覆盖采样参数链路。
