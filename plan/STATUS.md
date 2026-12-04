# STATUS

当前能力、在办工作与阻塞。覆盖边界见 [MODEL §4](../docs/MODEL.md#4-精确性链条)，复现入口见 [BUILD §7](../docs/BUILD.md#7-测试清单)。

## 当前能力（引擎 0.1.89，CPU scalar，单序列单 token）

- 量化基础：FP4/FP8 格式、反量化、分组点积、动态激活量化，均有 ref 与 scalar。
- FFN：router、FP4 routed 专家、FP8 shared 专家、完整 MoE 与 mHC/RMSNorm 残差子层，已通过真实 checkpoint 对照。FP4 专家投影支持默认关闭的输出行并行，串并逐位对照与两侧测量通过（[P0082](p0082-cpu-row-parallel.md)）。默认关闭的乘积查表保持 scalar 数值契约，真实单步、微基准及固定 worker 的短文本端到端对照通过（[P0084](p0084-cpu-hotspot-optimization.md)）。
- Attention 基础：Q/KV 投影、输出投影、RoPE、sink 稀疏注意力。默认关闭的 FP8/BF16 投影行并行与逐层计时已交付；四步及真实短步逐位对照、AB/BA 收益与回归通过（[P0085](p0085-cpu-hotspot-optimization.md)，[测量](../bench/results/2026-11-30-p0085-projection-parallel/README.md)）。
- SWA 层：layer.0 完整 Block、layer.1 Engram 层与 layer.0→1 双层连续前向。
- ratio-2 编码器：Full/Reuse 完整 Block；layer.0→19 session 自持状态与工作区，层 1/14 先消费 Engram，三 Full 独立压缩历史与 pending，Reuse 借用本组同一步主前缀与选择。真实 layer.14→15 三步对照通过（[P0077](p0077-encoder-forward.md)）。
- ratio-1 层：Full / Reindex / Reuse 完整 Block；layer.20→39 解码器 session 自持状态与工作区，支持连续单 token 前向，全部 Reindex 借用同一步 Full 候选池，Reuse 消费本组选择。
- 模型级前向：`ModelSession` 从 token id 与显式 Engram 行材料连续推进至完整 logits / 贪心 token；小尺寸完整层序两步 parity 与真实首尾抽样对照通过（[P0078](p0078-model-forward.md)）。
- Engram 自动供行：三表离线生成；`EngramLookup` 连续选行并读取两层原始材料，失败保留历史与结果。小尺寸消费组合与真实两层五 token 行/BF16 对照通过（[P0079](p0079-engram-lookup.md)）。
- 模型运行器：`ModelArtifact` 加载固定 checkpoint，`df_model_run` 自动供行并贪心回喂；小尺寸三步 parity 与真实全主干首步完整 logits 对照通过（[P0080](p0080-model-runner.md)）。CUDA 路径与目标机验证尚未开始。
- 文本工具：`tools/text_codec.py` 支持原始文本/文本聊天编码及 token-id 解码（[P0081](p0081-text-codec.md)）；DSML 工具定义、调用历史、结果编码与完整 completion 解析通过官方固定字节/token、CLI 及小尺寸生成消费验证（[P0086](p0086-dsml-tool-codec.md)），调用见 [BUILD §7.5](../docs/BUILD.md#75-按领域)。

- 文本连续生成：`tools/text_generate.py` 接通编码、运行器与解码；两 prompt + 两回喂完整 logits parity、真实文本闭环与 CPU 分项基线通过（[P0083](p0083-text-generation-baseline.md)），复现见 [BUILD §3.3](../docs/BUILD.md#33-文本连续生成与-cpu-测量)。
- 开发门禁与冻结语料：落地 [D0062](decisions/d0062-cpu-accel-verification-chain.md) 下游 CPU 加速直接对照默认 scalar 契约；CTest `golden` 无损分片（225→299）与合成参照缓存通过全量及组级 ASan；冻结五类 `bench/prompts/` 语料与 `tools.bench_prompts` 校验，并定稿 trace 导出交接契约（[P0089](p0089-devflow-gate-prompts.md)）。
- CPU 常驻线程池与多核扩展：`df_platform` 常驻池、sysfs 物理核/NUMA 亲和及 `head`/`attention_body`/`shared_expert`/`engram` 默认关闭行/头并行已交付；全开关 C++ scalar 逐位对照、ASan 零泄漏及 ENV-A 58 核 4.77× 收益通过（[P0087](p0087-cpu-threadpool-parallel.md)，[测量](../bench/results/2026-12-03-p0087-cpu-threadpool/README.md)）。

- 常驻模型与服务闭环：`df_model_run --serve-stdio` 复用模型加载，支持会话重置/续跑、确定性采样、EOS/文本 stop 与取消；纯标准库 HTTP/SSE 提供 OpenAI 文本聊天、reasoning/DSML 工具调用及健康/指标入口。Debug/Release 各 307 项与 artifact ASan 6 项通过（[P0088](p0088-runner-serving-loop.md)），契约与入口见 [BUILD §3.1](../docs/BUILD.md#31-token-id-模型运行器)、[§7.5](../docs/BUILD.md#75-按领域)。
- CPU AVX-512F 微核：`DF_CPU_SIMD=1` 加速 FP4/FP8，58 核模型降 16.40% 且 logits 逐位一致（[P0090](p0090-cpu-avx512-bitexact.md)）。

## 在办

| 工作项 | 状态 | 下一步或阻塞 |
| --- | --- | --- |
| [P0005 — 部署资质检查与首台验证](p0005-hardware-qualification.md) | draft | 缺目标机与 CUDA 探针构建环境 |
