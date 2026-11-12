# STATUS

当前能力、在办工作与阻塞。覆盖边界见 [MODEL §4](../docs/MODEL.md#4-精确性链条)，复现入口见 [BUILD §7](../docs/BUILD.md#7-测试清单)。

## 当前能力（引擎 0.1.70，CPU scalar，单序列单 token）

- 量化基础：FP4/FP8 格式、反量化、分组点积、动态激活量化，均有 ref 与 scalar。
- FFN：router、FP4 routed 专家、FP8 shared 专家、完整 MoE 与 mHC/RMSNorm 残差子层，已通过真实 checkpoint 对照。
- Attention 基础：Q/KV 投影、输出投影、RoPE、sink 稀疏注意力。
- SWA 层：layer.0 完整 Block、layer.1 Engram 层与 layer.0→1 双层连续前向。
- ratio-2 压缩层：Compressor、双路压缩 KV、Full Indexer、压缩注意力跨步状态与 Reuse 交接（layer.2→3）。
- ratio-1 层：Full / Reindex / Reuse 三种注意力跨步状态；Full 与 Reuse 完整 Block（layer.20、layer.21）。
- 未开始：多层 forward 调度、完整模型 oracle、CUDA 路径、目标机验证、性能基线；不可部署。

## 在办

| 工作项 | 状态 | 下一步或阻塞 |
| --- | --- | --- |
| [P0072 — 试点内部边界收敛（src/core）](p0072-core-internal-boundary.md) | active | 分支 `p0072-core-internal-boundary` 上梳理 core 的防御与调用关系 |
| [P0070 — 编译选项检查器覆盖与 ASan 预载子测试](p0070-build-check-gaps.md) | draft | ASan 子测试已随 P0071 删除，剩编译选项检查器缺口；待确认范围 |
| [P0005 — 部署资质检查与首台验证](p0005-hardware-qualification.md) | draft | 缺目标机与 CUDA 探针构建环境 |
