# STATUS

当前能力、在办工作与阻塞。覆盖边界见 [MODEL §4](../docs/MODEL.md#4-精确性链条)，复现入口见 [BUILD §7](../docs/BUILD.md#7-测试清单)。

## 当前能力（引擎 0.1.77，CPU scalar，单序列单 token）

- 量化基础：FP4/FP8 格式、反量化、分组点积、动态激活量化，均有 ref 与 scalar。
- FFN：router、FP4 routed 专家、FP8 shared 专家、完整 MoE 与 mHC/RMSNorm 残差子层，已通过真实 checkpoint 对照。
- Attention 基础：Q/KV 投影、输出投影、RoPE、sink 稀疏注意力。
- SWA 层：layer.0 完整 Block、layer.1 Engram 层与 layer.0→1 双层连续前向。
- ratio-2 编码器：Full/Reuse 完整 Block；layer.0→19 session 自持状态与工作区，层 1/14 先消费 Engram，三 Full 独立压缩历史与 pending，Reuse 借用本组同一步主前缀与选择。真实 layer.14→15 三步对照通过（[P0077](p0077-encoder-forward.md)）。
- ratio-1 层：Full / Reindex / Reuse 完整 Block；layer.20→39 解码器 session 自持状态与工作区，支持连续单 token 前向，全部 Reindex 借用同一步 Full 候选池，Reuse 消费本组选择。
- 未开始：CUDA 路径、目标机验证、性能基线；模型级 forward 验证见在办 P0078；不可部署。

## 在办

| 工作项 | 状态 | 下一步或阻塞 |
| --- | --- | --- |
| [P0005 — 部署资质检查与首台验证](p0005-hardware-qualification.md) | draft | 缺目标机与 CUDA 探针构建环境 |
| [P0078 — 模型级连续单 token 前向与 logits](p0078-model-forward.md) | active | 技术验收与代码审阅通过：Debug/Release 各 215/215、ASan 7/7、真实首尾黄金；待提交与合入关口 |
