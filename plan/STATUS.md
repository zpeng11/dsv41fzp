# STATUS

当前能力、在办工作与阻塞。覆盖边界见 [MODEL §4](../docs/MODEL.md#4-精确性链条)，复现入口见 [BUILD §7](../docs/BUILD.md#7-测试清单)。

## 当前能力（引擎 0.1.76，CPU scalar，单序列单 token）

- 量化基础：FP4/FP8 格式、反量化、分组点积、动态激活量化，均有 ref 与 scalar。
- FFN：router、FP4 routed 专家、FP8 shared 专家、完整 MoE 与 mHC/RMSNorm 残差子层，已通过真实 checkpoint 对照。
- Attention 基础：Q/KV 投影、输出投影、RoPE、sink 稀疏注意力。
- SWA 层：layer.0 完整 Block、layer.1 Engram 层与 layer.0→1 双层连续前向。
- ratio-2 压缩层：Compressor、双路压缩 KV、Full Indexer、压缩注意力跨步状态与 Reuse 交接（layer.2→3）。
- ratio-1 层：Full / Reindex / Reuse 完整 Block；layer.20→39 解码器 session 自持状态与工作区，支持连续单 token 前向，全部 Reindex 借用同一步 Full 候选池，Reuse 消费本组选择。
- 未开始：完整模型 forward 调度与 oracle、CUDA 路径、目标机验证、性能基线；不可部署。

## 在办

| 工作项 | 状态 | 下一步或阻塞 |
| --- | --- | --- |
| [P0077 — 完整编码器连续单 token 会话](p0077-encoder-forward.md) | active | 实现与验收完成，待收尾 |
| [P0005 — 部署资质检查与首台验证](p0005-hardware-qualification.md) | draft | 缺目标机与 CUDA 探针构建环境 |
