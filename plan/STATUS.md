# STATUS — 状态页

状态信息的唯一归宿（状态不进 docs，README 只做路由）。本页只写当前能力、在办工作与阻塞项；过程与证据在对应 P/D，覆盖边界在 [MODEL §4](../docs/MODEL.md#4-精确性链条)。

## 当前阶段

**开发阶段初期：已有 CPU 格式、反量化、专家分组点积、动态激活量化及压缩 KV/Indexer Q/K 固定双配置 FP4 动态量化参照与生产 scalar，单 token 线性层、SwiGLU 桥与完整 FP4 专家生产 scalar、主干 MoE 路由 CPU 参照及生产 scalar 与合成专家接口验证、routed 分支 CPU 参照及生产 scalar 与多专家聚合验证、FP8×FP8 块缩放单输出点积 CPU 参照及生产 scalar、单 token FP8 共享专家 CPU 参照及生产 scalar、单 token 主干完整 MoE CPU 参照、生产 scalar 与合流验证，以及官方 checkpoint 清点、选定行、完整 w1、固定 FP4 专家与 FP8 共享专家三矩阵验证入口、固定层完整 MoE 真实 checkpoint 组合验证入口，以及单 token mHC/RMSNorm CPU 参照、同契约生产 scalar 与受控子层 Single-Pass 接线验证，单 token FFN 子层组合参照、生产 scalar 与固定层真实 checkpoint 闭环，以及单 token FP8 矩阵与 RoPE 前完整 Q/共享 KV 投影参照、生产 scalar 和固定层真实 checkpoint 闭环，BF16 分组收缩与完整注意力输出投影参照、生产 scalar 及固定层真实 checkpoint 闭环，以及模型固定双配置 RoPE 频率生成与正逆旋转参照、生产 scalar，单 query 无状态稀疏注意力参照、生产 scalar 及固定层 sink 真实权重闭环，以及显式窗口快照上的单 token 纯 SWA 组合参照、生产 scalar 与固定层真实权重组合验证，及带 mHC/RMSNorm 残差包装的纯 SWA Attention 子层参照、生产 scalar 与固定层真实组合验证，以及显式窗口快照上的 layer.0 单 token 完整纯 SWA Block 参照、生产 scalar 与固定层真实权重组合验证，及显式有序行材料上的 layer.1 单 token Engram 消费参照、生产 scalar 与固定层真实权重验证，以及显式行材料与窗口快照上的 layer.1 单 token 完整层参照、生产 scalar 与正式真实权重贯通验证，及固定 layer.0→layer.1 单 token 连续前向参照、生产 scalar 与正式双层真实权重组合验证，以及 ratio-2 单 token Compressor 参照、生产 scalar、显式跨步状态与 layer.2 正式真实权重对照，及同一压缩 latent 派生主 KV/索引 K 的双路参照、生产 scalar 与 layer.2 五张量正式真实贯通，以及显式完整索引 K 历史上的单 query Full Indexer 参照、生产 scalar 与 layer.2 十一张量正式真实检索贯通，以及显式 SWA/双路压缩历史上的单 token Full 压缩注意力主体参照、生产 scalar 与 layer.2 二十一张量正式真实贯通，及单序列 ratio-2 Full 压缩注意力跨步状态参照、生产 scalar、统一提交与 layer.2 正式真实步进闭环，以及单 token Reuse 压缩注意力、Full 正式选择发布的参照/生产 scalar 与 layer.2→layer.3 正式真实共享交接闭环，及 ratio-1 索引行生产、完整历史 Full 检索与候选池正式发布的参照/生产 scalar 和 layer.20 正式真实贯通闭环，及显式候选池内 ratio-1 Reindex 检索、全局裸槽正式选择的参照/生产 scalar 与 layer.20→layer.24 正式真实索引交接闭环，以及 ratio-1 同源主 KV／索引 K 双路行参照、生产 scalar 与 layer.20 四张量正式真实闭环，以及显式 SWA/同源双路历史上的 ratio-1 Full 主注意力单步参照、生产 scalar、正式选择/候选池统一交付与 layer.20 正式真实消费闭环，及显式源池/共享双路历史上的 ratio-1 Reindex 主注意力单步参照、生产 scalar、正式选择统一交付与 layer.20→layer.24 正式真实共享消费闭环，以及 ratio-1 Reuse 主注意力参照/生产 scalar、只读正式选择适配与 layer.20→layer.24→layer.25 正式真实共享交接闭环，及单序列 ratio-1 Full 主注意力跨步状态参照、生产 scalar、统一提交与 layer.20 正式真实步进闭环，以及单序列 ratio-1 Reindex 本层跨步状态参照、生产 scalar、只读共享借用、统一提交与 layer.20→layer.24 正式真实runtime交接闭环，及单序列 ratio-1 Reuse 本层最小跨步状态参照/生产 scalar、只读共享借用与统一提交、layer.20→layer.24→layer.25 三 runtime 正式真实连续交接闭环，以及单序列 ratio-1 Full Attention 残差子层参照/生产 scalar、hc_post 后统一交付与 layer.20 正式五步真实权重闭环，及单序列 ratio-1 Full 完整 Block 参照/生产 scalar、整块统一交付与 layer.20 五步真实组合（按授权继承开发真实证据，非干净formal_clean真实），以及单序列 ratio-1 Reuse Attention 残差子层参照/生产 scalar、hc_post 后本层统一交付与 layer.20→21 正式五步真实组合（Full 源端 Python 按获审完整证据继承，本层独立求值、C++ 两层实际执行），以及单序列 ratio-1 Reuse 完整 Block 参照/生产 scalar、Attention→FFN 两接缝与 layer.21 同次真实权重闭环（shared/selection 按 P0066 已审身份继承，源码外干净候选 formal 1 步）。** 推理引擎、CUDA 路径、完整 FP32 模型 oracle、目标机验证与引擎性能基线均未开始，不可部署。

## 当前工作项

| 工作项 | 状态 | 下一步或阻塞 |
| --- | --- | --- |
| [P0067 — ratio-1 Reuse 完整 Block 与 layer.21 真实权重闭环](p0067-ratio1-reuse-block-closure.md) | completed | 已最终人工验收；`1e19819` 源码外干净候选 formal 1 步 Release 普通 28,016 项 + trace 两接缝 20,484 项 0 失败，formal_clean=true/dirty=false；Debug/Release/core ASan+UBSan 增量全过，C++ 边界/错误检出补证完成。MODEL §4/BUILD §7 已登记、knowledge updated、followups=[]；本地 --no-ff 合入并结项，版本 0.1.67，不重复长验证、未推送/tag |
| [P0066 — ratio-1 Reuse Attention 残差子层与代表层真实权重闭环](p0066-ratio1-reuse-attention-sublayer-closure.md) | completed | 已最终人工验收；aa9837e独立干净三配置增量、36原生直接回归/11组scalar/25方法跨窗有效合成及唯一五步Release普通/trace384550项位一致，formal_clean=true/dirty=false；Full源证据按身份继承，本层新求值，原失败/补验与限制保留。1ec5eaf/efadc9d仅知识/证据登记，独立非数值核查无阻塞；本地--no-ff合入并结项，knowledge updated、followups=[]、版本0.1.66，不重复长验证、未推送/tag |
| [P0065 — ratio-1 Full 完整 Block 与 layer.20 真实权重闭环](p0065-ratio1-block-closure.md) | completed | 按用户明确不重复长验证的授权，以f2aa303干净新增增量与已审开发真实身份继承组合验收；独立证据/知识核定无阻塞，本地--no-ff合入并结项，knowledge updated、followups=[]、版本0.1.65；formal_clean真实未成立边界保留 |
| [P0005 — 部署资质检查与首台验证](p0005-hardware-qualification.md) | draft | 缺目标机与 CUDA 探针构建环境，暂未启动 |

## 已验收入口

| 入口 | 契约 | 证据 |
| --- | --- | --- |
| `ref/ratio1_reuse_block.py` | [RATIO1_REUSE_BLOCK §1～§3](../docs/RATIO1_REUSE_BLOCK.md)；覆盖见 MODEL §4 | [P0067](p0067-ratio1-reuse-block-closure.md) 已审11方法小尺寸五步参照及披露限制；完整形状formal 1步真实按身份继承，已结项 |
| `df::block::ratio1_reuse_block_step` | [RATIO1_REUSE_BLOCK §4](../docs/RATIO1_REUSE_BLOCK.md#4-c-接口与整体交付)；覆盖见 MODEL §4 | P0067 三配置四入口及边界数值/结构拒绝补证通过；受测实现固定于`1e19819`后仅测试/知识变更，已结项 |
| `tools/ckpt_ratio1_reuse_block.py` 与 `df_ratio1_reuse_block_ckpt_exec` layer.21 | [RATIO1_REUSE_BLOCK §5](../docs/RATIO1_REUSE_BLOCK.md#5-layer21-联合绑定与知识路由)；覆盖见 MODEL §4 | P0067 源码外干净候选formal 1步Release普通28,016项 + trace两接缝20,484项逐位0失败，formal_clean=true/dirty=false；shared/selection按P0066身份继承，本层独立求值，已结项，版本0.1.67 |
| `ref/ratio1_reuse_attention_sublayer.py` | [RATIO1_REUSE_ATTENTION_SUBLAYER §1～§3](../docs/RATIO1_REUSE_ATTENTION_SUBLAYER.md)；覆盖见MODEL §4 | [P0066](p0066-ratio1-reuse-attention-sublayer-closure.md) 已审30方法有效参照与披露限制，按身份继承不重跑；知识核定完成并结项 |
| `df::attn::ratio1_reuse_attention_sublayer_step` | [RATIO1_REUSE_ATTENTION_SUBLAYER §4](../docs/RATIO1_REUSE_ATTENTION_SUBLAYER.md#4-c-接口与整体交付)；覆盖见MODEL §4 | P0066 已审生产/三TU变体/hc_post内部失败；aa9837e干净三配置24新增原生/12直接回归及11组共享scalar，后置记录未改受测实现，已结项 |
| `tools/ckpt_ratio1_reuse_attention_sublayer.py` 与 `df_ratio1_reuse_attention_sublayer_ckpt_exec` layer.20→21 | [RATIO1_REUSE_ATTENTION_SUBLAYER §5](../docs/RATIO1_REUSE_ATTENTION_SUBLAYER.md#5-layer20layer21-真实绑定与知识路由)；覆盖见MODEL §4 | P0066 干净25方法跨窗有效合成、一次formal_clean五步Release普通/trace384550项及独立审计通过；Full源证据与源转换核验按身份继承，本层新参照五次。已最终验收、本地--no-ff合入，knowledge updated、无followups、版本0.1.66 |
| `ref/ratio1_block.py` | [RATIO1_BLOCK §1～§3](../docs/RATIO1_BLOCK.md)；覆盖见 MODEL §4 | [P0065](p0065-ratio1-block-closure.md) 已审22方法单窗及独立审计，按身份继承不重跑；按用户授权完成知识核定并结项 |
| `df::block::ratio1_block_step` | [RATIO1_BLOCK §4](../docs/RATIO1_BLOCK.md#4-c-接口与整体交付)；覆盖见 MODEL §4 | P0065 已审生产/三TU变体；f2aa303源码外干净三配置12原生、六必要直接回归和17共享方法通过，受测实现不变继承至13c914c并合入，已结项 |
| `tools/ckpt_ratio1_block.py` 与 `df_ratio1_block_ckpt_exec` layer.20 完整 Block | [RATIO1_BLOCK §5](../docs/RATIO1_BLOCK.md#5-layer20-联合绑定与知识路由)；覆盖见 MODEL §4 | P0065 f2aa303干净16合成单窗通过；开发五步三配置六模式1015380项逐位对照及独立审计通过，721非知识blob同。用户明确不重复长验证，以组合证据验收；未完成formal真实不计通过、原dirty/nonformal不改标。已本地--no-ff合入，knowledge updated、无followups、版本0.1.65 |
| `ref/ratio1_attention_sublayer.py` | [RATIO1_ATTENTION_SUBLAYER §1～§3](../docs/RATIO1_ATTENTION_SUBLAYER.md)；覆盖见 MODEL §4 | [P0064](p0064-ratio1-attention-sublayer-closure.md) 已审27方法有效独立参照及披露限制，候选仅EOF空白清理、整文件AST一致；按用户授权完成正式验证与知识核定，已结项 |
| `df::attn::ratio1_attention_sublayer_step` | [RATIO1_ATTENTION_SUBLAYER §4](../docs/RATIO1_ATTENTION_SUBLAYER.md#4-c-接口与整体交付)；覆盖见 MODEL §4 | P0064 已审生产及82f74b1干净三配置12新增原生/六必要直接回归、一次20方法共享对照；702非知识blob一致继承至e563264，已结项 |
| `tools/ckpt_ratio1_attention_sublayer.py` 与 `df_ratio1_attention_sublayer_ckpt_exec` layer.20 残差子层 | [RATIO1_ATTENTION_SUBLAYER §5](../docs/RATIO1_ATTENTION_SUBLAYER.md#5-layer20-绑定与知识路由)；覆盖见 MODEL §4 | [P0064](p0064-ratio1-attention-sublayer-closure.md) 受测82f74b1干净25方法单窗与formal_clean五步三配置六模式938,520项；独立正式证据/知识复核无阻塞，按用户授权本地--no-ff合入并结项，knowledge updated、无followups，版本0.1.64 |
| `ref/ratio1_reuse_attention_runtime.py` | [RATIO1_REUSE_ATTENTION_RUNTIME §1～§3](../docs/RATIO1_REUSE_ATTENTION_RUNTIME.md)；覆盖见 MODEL §4 | [P0063](p0063-ratio1-reuse-attention-runtime-closure.md) 参照23方法单稳定窗、独立审计及披露限制已获最终人工验收，已结项 |
| `df::attn::ratio1_reuse_attention_step` | [RATIO1_REUSE_ATTENTION_RUNTIME §4](../docs/RATIO1_REUSE_ATTENTION_RUNTIME.md#4-c-接口与本层提交)；覆盖见 MODEL §4 | P0063 已审开发生产证据及393b504干净三配置12新增原生/六直接回归、一次27方法共享对照；627代码blob一致继承至582b14c，已最终人工验收并结项 |
| `tools/ckpt_ratio1_reuse_attention_runtime.py` 与 `df_ratio1_reuse_attention_runtime_ckpt_exec` layer.20→layer.24→layer.25 runtime交接 | [RATIO1_REUSE_ATTENTION_RUNTIME §5](../docs/RATIO1_REUSE_ATTENTION_RUNTIME.md#5-三层真实绑定与知识路由)；覆盖见 MODEL §4 | [P0063](p0063-ratio1-reuse-attention-runtime-closure.md) 受测393b504干净29方法单窗及formal_clean五步真实三配置普通入口338,865项；正式独立审计更正版/知识复核通过，原失败与修订来源保留，已最终人工验收、本地--no-ff合入并结项，版本0.1.63 |
| `ref/reindex_attention_runtime.py` | [REINDEX_ATTENTION_RUNTIME §1～§3](../docs/REINDEX_ATTENTION_RUNTIME.md)；覆盖见 MODEL §4 | [P0062](p0062-reindex-attention-runtime-closure.md) 已审独立参照、31方法两窗有效覆盖及历史限制，已最终验收结项 |
| `df::attn::reindex_attention_step` | [REINDEX_ATTENTION_RUNTIME §4](../docs/REINDEX_ATTENTION_RUNTIME.md#4-c-接口存储与提交)；覆盖见 MODEL §4 | P0062 已审生产与50c7f45干净三配置12新增原生/六直接回归/28方法，209份相关blob一致继承至2208820、生产核心延续至6132b71；已最终验收结项 |
| `tools/ckpt_reindex_attention_runtime.py` 与 `df_reindex_attention_runtime_ckpt_exec` layer.20→layer.24 runtime交接 | [REINDEX_ATTENTION_RUNTIME §5](../docs/REINDEX_ATTENTION_RUNTIME.md#5-layer20layer24-绑定与知识路由)；覆盖见 MODEL §4 | P0062 受测2208820干净28方法/五步真实六模式500,910项及6132b71干净3方法/严格ASan两模式聚合补证，独立审计通过并解除BLOCK-01；原报告与失败保留，已最终人工验收、本地--no-ff合入并结项，版本0.1.62 |
| `ref/ratio1_attention_runtime.py` | [RATIO1_ATTENTION_RUNTIME §1～§3](../docs/RATIO1_ATTENTION_RUNTIME.md)；覆盖见 MODEL §4 | [P0061](p0061-ratio1-attention-runtime-closure.md) 已审独立参照、30方法跨窗有效覆盖及历史限制，已最终验收结项 |
| `df::attn::ratio1_attention_step` | [RATIO1_ATTENTION_RUNTIME §4](../docs/RATIO1_ATTENTION_RUNTIME.md#4-c-接口容量与存储)；覆盖见 MODEL §4 | P0061 已审生产及受测58b56f9的干净三配置12新增原生/12直接回归/19方法，195份src/include/ref blob一致继承到66ede14；包装失败及补证口径保留，已最终验收结项 |
| `tools/ckpt_ratio1_attention_runtime.py` 与 `df_ratio1_attention_runtime_ckpt_exec` layer.20 跨步真实贯通 | [RATIO1_ATTENTION_RUNTIME §5](../docs/RATIO1_ATTENTION_RUNTIME.md#5-layer20-绑定与知识路由)；覆盖见 MODEL §4 | P0061 受测66ede14的干净三配置20方法、formal_clean五步真实六模式266,400项及独立审计通过，已最终人工验收、本地--no-ff合入并结项，版本0.1.61 |
| `ref/ratio1_reuse_attention.py` | [RATIO1_REUSE_ATTENTION §1～§3](../docs/RATIO1_REUSE_ATTENTION.md)；覆盖见 MODEL §4 | [P0060](p0060-ratio1-reuse-attention-closure.md) 已审独立参照、43方法有效覆盖、三窗继承及限制；正式阶段仅核身份继承，已验收结项 |
| `df::attn::ratio1_reuse_attention` 与 `make_ratio1_reuse_selection` | [RATIO1_REUSE_ATTENTION §4](../docs/RATIO1_REUSE_ATTENTION.md#4-c-接口工作区与统一交付)；覆盖见 MODEL §4 | P0060 已审生产/源码变体及限制；受测5c97eb6另完成独立干净三配置12原生和24方法共享对照，独立审计通过，已验收结项 |
| `tools/ckpt_ratio1_reuse_attention.py` 与 `df_ratio1_reuse_attention_ckpt_exec` layer.20→layer.24→layer.25 真实共享交接 | [RATIO1_REUSE_ATTENTION §5](../docs/RATIO1_REUSE_ATTENTION.md#5-layer20layer24layer25-真实绑定与知识路由)；覆盖见 MODEL §4 | P0060 同受测5c97eb6的独立干净30方法及formal_clean五步真实六模式、三份独立审计通过；历史超时/恢复和取证限制保留，已本地 --no-ff 合入并结项，版本0.1.60 |
| `ref/reindex_attention.py` | [REINDEX_ATTENTION §1～§3](../docs/REINDEX_ATTENTION.md)；覆盖见 MODEL §4 | [P0059](p0059-reindex-attention-closure.md) 已审独立参照、45方法有效覆盖及最终人工验收 |
| `df::attn::reindex_attention` | [REINDEX_ATTENTION §4](../docs/REINDEX_ATTENTION.md#4-c-接口工作区与统一交付)；覆盖见 MODEL §4 | P0059 已审生产及受测 df8aa4f 的独立干净三配置12个原生结果、34方法共享对照，最终人工验收 |
| `tools/ckpt_reindex_attention.py` 与 `df_reindex_attention_ckpt_exec` layer.20→layer.24 主注意力真实交接 | [REINDEX_ATTENTION §5](../docs/REINDEX_ATTENTION.md#5-layer20layer24-真实绑定与知识路由)；覆盖见 MODEL §4 | P0059 同受测提交30方法合成、formal_clean 五步真实六模式与独立审计，已最终验收及本地 --no-ff 合入，版本0.1.59 |
| `ref/ratio1_attention.py` | [RATIO1_ATTENTION §1～§3](../docs/RATIO1_ATTENTION.md)；覆盖见 MODEL §4 | [P0058](p0058-ratio1-attention-closure.md) 已审独立参照、37方法新增有效覆盖及最终人工验收 |
| `df::attn::ratio1_attention` | [RATIO1_ATTENTION §4](../docs/RATIO1_ATTENTION.md#4-c-接口工作区与统一交付)；覆盖见 MODEL §4 | P0058 已审生产、三类实际源码变体及受测提交 `3a42c62` 的独立干净三配置12个原生结果、27方法共享对照，最终人工验收 |
| `tools/ckpt_ratio1_attention.py` 与 `df_ratio1_attention_ckpt_exec` layer.20 主注意力真实闭环 | [RATIO1_ATTENTION §5](../docs/RATIO1_ATTENTION.md#5-layer20-真实绑定与知识路由)；覆盖见 MODEL §4 | P0058 同受测提交30方法合成、formal_clean 五步三配置六模式、独立审计/封存及最终人工验收，已本地 --no-ff 合入，版本0.1.58 |
| `ref/ratio1_kv.py` | [RATIO1_KV §1～§3](../docs/RATIO1_KV.md)；覆盖见 MODEL §4 | [P0057](p0057-ratio1-kv-closure.md) 已审独立参照、33项新增验证及最终人工验收 |
| `df::attn::ratio1_kv` | [RATIO1_KV §4](../docs/RATIO1_KV.md#4-c-接口存储与整体交付)；覆盖见 MODEL §4 | P0057 已审生产、三类源码变体及受测提交 `9024828` 的独立干净三配置新增增量、最终人工验收 |
| `tools/ckpt_ratio1_kv.py` 与 `df_ratio1_kv_ckpt_exec` layer.20 双路行真实闭环 | [RATIO1_KV §5](../docs/RATIO1_KV.md#5-layer20-真实绑定与知识路由)；覆盖见 MODEL §4 | P0057 同受测提交 formal_clean 五步三配置六模式、独立核验及最终人工验收，已本地 --no-ff 合入，版本0.1.57 |
| `ref/reindex_indexer.py` | [REINDEX_INDEXER §1～§3](../docs/REINDEX_INDEXER.md)；覆盖见 MODEL §4 | [P0056](p0056-reindex-indexer-closure.md) 已审独立参照及41项新增验证、最终人工验收 |
| `df::attn::reindex_indexer` | [REINDEX_INDEXER §4](../docs/REINDEX_INDEXER.md#4-c-接口存储与交付)；覆盖见 MODEL §4 | P0056 已审生产及三类实际源码变体、受测提交 `88b0f97` 的独立干净三配置新增增量、最终人工验收 |
| `tools/ckpt_reindex_indexer.py` 与 `df_reindex_indexer_ckpt_exec` layer.20→layer.24 真实索引交接 | [REINDEX_INDEXER §5](../docs/REINDEX_INDEXER.md#5-layer20layer24-真实绑定与知识路由)；覆盖见 MODEL §4 | P0056 同受测提交 formal_clean 五步三配置六模式、独立核验及最终人工验收，已本地 --no-ff 合入，版本0.1.56 |
| `ref/ratio1_index_k.py` 与 `ref/candidate_indexer.py` | [CANDIDATE_INDEXER §1～§3](../docs/CANDIDATE_INDEXER.md)；覆盖见 MODEL §4 | [P0055](p0055-candidate-indexer-closure.md) 已审参照及55项新增验证、最终人工验收 |
| `df::attn::ratio1_index_k` 与 `candidate_indexer` | [CANDIDATE_INDEXER §4](../docs/CANDIDATE_INDEXER.md#4-c-接口与交付)；覆盖见 MODEL §4 | P0055 已审生产、四类源码变体及受测提交 `77174de` 的独立干净三配置新增增量、最终人工验收 |
| `tools/ckpt_candidate_indexer.py` 与 `df_candidate_indexer_ckpt_exec` layer.20 真实贯通 | [CANDIDATE_INDEXER §5](../docs/CANDIDATE_INDEXER.md#5-layer20-真实绑定与知识路由)；覆盖见 MODEL §4 | P0055 formal_clean 五步三配置六模式、独立审计及最终人工验收，已本地 --no-ff 合入，版本0.1.55 |
| `ref/reuse_compressed_attention.py` 与 `ref/compressed_attention_publish.py` | [REUSE_COMPRESSED_ATTENTION §1～§3](../docs/REUSE_COMPRESSED_ATTENTION.md)、[COMPRESSED_ATTENTION_RUNTIME §6](../docs/COMPRESSED_ATTENTION_RUNTIME.md#6-full-正式选择发布)；覆盖见 MODEL §4 | [P0054](p0054-reuse-compressed-attention-closure.md) 已审参照及新增验证 |
| `df::attn::reuse_compressed_attention` 与 `compressed_attention_step_publish` | [REUSE_COMPRESSED_ATTENTION §4](../docs/REUSE_COMPRESSED_ATTENTION.md#4-c-接口工作区与交付)、Full 发布契约 §6；覆盖见 MODEL §4 | P0054 已审生产、独立干净三配置新增增量及最终人工验收 |
| `tools/ckpt_reuse_compressed_attention.py` 与 `df_reuse_compressed_attention_ckpt_exec` layer.2→layer.3 真实交接 | [REUSE_COMPRESSED_ATTENTION §5](../docs/REUSE_COMPRESSED_ATTENTION.md#5-layer2layer3-真实绑定与知识路由)；覆盖见 MODEL §4 | P0054 formal_clean 五步三配置六模式、独立审计及最终人工验收 |
| `ref/compressed_attention_runtime.py` 单序列 Full 跨步状态参照 | [COMPRESSED_ATTENTION_RUNTIME §1～§3](../docs/COMPRESSED_ATTENTION_RUNTIME.md)；覆盖见 MODEL §4 | [P0053](p0053-compressed-attention-runtime-closure.md) 已审参照及 34 项新增验证 |
| `df::attn::compressed_attention_step` 单序列 Full 跨步生产 scalar | [COMPRESSED_ATTENTION_RUNTIME §4](../docs/COMPRESSED_ATTENTION_RUNTIME.md#4-c-接口容量与存储)；覆盖见 MODEL §4 | P0053 已审生产、独立干净三配置新增增量、覆盖限定及最终人工验收 |
| `tools/ckpt_compressed_attention_runtime.py` 与 `df_compressed_attention_runtime_ckpt_exec` layer.2 跨步真实贯通 | [COMPRESSED_ATTENTION_RUNTIME §5](../docs/COMPRESSED_ATTENTION_RUNTIME.md#5-layer2-绑定与知识路由)；覆盖见 MODEL §4 | P0053 formal_clean 五步三配置六模式及最终人工验收 |
| `ref/compressed_attention.py` 单 token Full 压缩注意力参照 | [COMPRESSED_ATTENTION §1～§3](../docs/COMPRESSED_ATTENTION.md)；覆盖见 MODEL §4 | [P0052](p0052-compressed-attention-closure.md) 已审参照及 34 项新增验证 |
| `df::attn::compressed_attention` Full 压缩注意力生产 scalar | [COMPRESSED_ATTENTION §4](../docs/COMPRESSED_ATTENTION.md#4-c-接口容量与整体交付)；覆盖见 MODEL §4 | P0052 已审生产、独立干净三配置新增增量、覆盖限定及最终人工验收 |
| `tools/ckpt_compressed_attention.py` 与 `df_compressed_attention_ckpt_exec` layer.2 二十一张量贯通 | [COMPRESSED_ATTENTION §5](../docs/COMPRESSED_ATTENTION.md#5-layer2-真实绑定与知识路由)；覆盖见 MODEL §4 | P0052 formal_clean 五步三配置六模式及最终人工验收 |
| `ref/full_indexer.py` 单 query Full 检索参照 | [INDEXER §1～§3](../docs/INDEXER.md)；覆盖见 MODEL §4 | [P0051](p0051-full-indexer-closure.md) 已获人工审议的参照及 39 项新增验证 |
| `df::attn::full_indexer` 单 query Full 检索生产 scalar | [INDEXER §4](../docs/INDEXER.md#4-c-接口与存储)；覆盖见 MODEL §4 | P0051 已审生产、独立干净三配置新增增量、证据限定及最终人工验收 |
| `tools/ckpt_full_indexer.py` 与 `df_full_indexer_ckpt_exec` layer.2 十一张量真实检索贯通 | [INDEXER §5](../docs/INDEXER.md#5-layer2-真实绑定与知识路由)；覆盖见 MODEL §4 | P0051 formal_clean 三配置真实六模式对照及最终人工验收 |
| `ref/compressed_kv.py` ratio-2 主 KV/索引 K 双路参照 | [COMPRESSED_KV §1～§3](../docs/COMPRESSED_KV.md)；覆盖见 MODEL §4 | [P0050](p0050-compressed-kv-closure.md) 已获人工审议的参照及 33 项新增验证 |
| `df::attn::compressed_kv` 主 KV/索引 K 双路生产 scalar | [COMPRESSED_KV §4](../docs/COMPRESSED_KV.md#4-c-接口与整体提交)；覆盖见 MODEL §4 | P0050 已审生产、独立干净三配置新增增量、证据限定及最终人工验收 |
| `tools/ckpt_compressed_kv.py` 与 `df_compressed_kv_ckpt_exec` layer.2 双路真实贯通 | [COMPRESSED_KV §5](../docs/COMPRESSED_KV.md#5-layer2-绑定与知识路由)；覆盖见 MODEL §4 | P0050 formal_clean 三配置真实六模式对照及最终人工验收 |
| `ref/compressor.py` ratio-2 单 token 压缩参照 | [COMPRESSOR §1～§3](../docs/COMPRESSOR.md)；覆盖见 MODEL §4 | [P0049](p0049-compressor-closure.md) 已获人工审议的参照及 36 项新增验证 |
| `df::attn::compressor_step` ratio-2 生产 scalar | [COMPRESSOR §4](../docs/COMPRESSOR.md#4-c-接口与整体提交)；覆盖见 MODEL §4 | P0049 已审公共消费、实际源码变体、独立干净三配置增量及最终人工验收 |
| `tools/ckpt_compressor.py` 与 `df_compressor_ckpt_exec` layer.2 真实跨步对照 | [COMPRESSOR §5](../docs/COMPRESSOR.md#5-layer2-绑定与知识路由)；覆盖见 MODEL §4 | P0049 formal_clean 三配置真实六模式对照及最终人工验收 |
| `ref/fp4_act_quant.py` 压缩 KV / Indexer Q/K 固定双配置量化参照 | [FP4_ACTQUANT §1～§3](../docs/FP4_ACTQUANT.md)；覆盖见 MODEL §4 | [P0048](p0048-fp4-kv-index-quant-closure.md) 已获人工审议的参照及 34 项新增验证 |
| `df::quant::fp4_act_quant` 固定双配置生产 scalar | [FP4_ACTQUANT §4](../docs/FP4_ACTQUANT.md#4-c-接口与失败保证)；覆盖见 MODEL §4 | P0048 已审生产、真实生产变体、独立干净三配置增量及最终人工验收 |
| `ref/two_layer_forward.py` 固定双层连续前向参照 | [TWO_LAYER_FORWARD §1～§2](../docs/TWO_LAYER_FORWARD.md#1-输入与连续接线)；覆盖见 MODEL §4 | [P0047](p0047-two-layer-forward-closure.md) 已获人工审议的参照及新增验证 |
| `df::block::two_layer_forward` 固定双层生产 scalar | [TWO_LAYER_FORWARD §3](../docs/TWO_LAYER_FORWARD.md#3-c-接口与整体提交)；覆盖见 MODEL §4 | P0047 已审生产、独立干净三配置增量及最终人工验收 |
| `tools/ckpt_two_layer_forward.py` 与 `df_two_layer_forward_ckpt_exec` 固定双层真实组合 | [TWO_LAYER_FORWARD §4](../docs/TWO_LAYER_FORWARD.md#4-双层真实绑定与知识路由)；覆盖见 MODEL §4 | P0047 正式干净双层真实组合及最终人工验收 |
| `ref/layer1_block.py` layer.1 单 token 完整层参照 | [LAYER1_BLOCK §1～§2](../docs/LAYER1_BLOCK.md#1-输入接线与结果)；覆盖见 MODEL §4 | [P0046](p0046-layer1-block-closure.md) 已获人工审议的参照阶段 |
| `df::block::layer1_block` 完整层生产 scalar | [LAYER1_BLOCK §3](../docs/LAYER1_BLOCK.md#3-c-生产接口与整层提交)；覆盖见 MODEL §4 | P0046 已审生产及独立干净三配置增量 |
| `tools/ckpt_layer1_block.py` 与 `df_layer1_block_ckpt_exec` 固定层真实组合 | [LAYER1_BLOCK §4](../docs/LAYER1_BLOCK.md#4-layer1-真实绑定与知识路由)；覆盖见 MODEL §4 | P0046 正式干净真实组合及最终人工验收 |
| `ref/engram.py` layer.1 单 token Engram 消费参照 | [ENGRAM §1～§3](../docs/ENGRAM.md#1-材料与责任边界)；覆盖边界见 [MODEL §4](../docs/MODEL.md#4-精确性链条) | [P0045](p0045-engram-consumption-closure.md) 已获人工审议的参照阶段 |
| `df::attn::engram_consume` 生产 scalar | [ENGRAM §4](../docs/ENGRAM.md#4-生产接口与提交)；覆盖边界见 MODEL §4 | [P0045](p0045-engram-consumption-closure.md) 已审生产及独立干净增量 |
| `tools/ckpt_engram.py` 与 `df_engram_ckpt_exec` 固定层真实消费 | [ENGRAM §5](../docs/ENGRAM.md#5-固定层绑定与知识路由)；覆盖边界见 MODEL §4 | [P0045](p0045-engram-consumption-closure.md) 正式干净真实消费及最终人工验收 |
| `ref/swa_block.py` layer.0 单 token 完整 Block 参照 | [SWA_BLOCK §1～§3](../docs/SWA_BLOCK.md#1-输入与结果)；覆盖边界见 [MODEL §4](../docs/MODEL.md#4-精确性链条) | [P0044](p0044-swa-block-closure.md) 已获人工审议的参照阶段 |
| `df::block::swa_block` layer.0 完整 Block 生产 scalar | [SWA_BLOCK §4](../docs/SWA_BLOCK.md#4-c-生产接口与存储)；覆盖边界见 MODEL §4 | [P0044](p0044-swa-block-closure.md) 已审生产及独立干净增量 |
| `tools/ckpt_swa_block.py` 与 `df_swa_block_ckpt_exec` 首层完整 Block 真实组合 | [SWA_BLOCK §5](../docs/SWA_BLOCK.md#5-固定层绑定与验证路由)；覆盖边界见 MODEL §4 | [P0044](p0044-swa-block-closure.md) 正式干净真实组合及最终人工验收 |
| `ref/swa_sublayer.py` 纯 SWA Attention 子层参照 | [SWA_SUBLAYER §1～§3](../docs/SWA_SUBLAYER.md#1-输入与结果)；覆盖边界见 [MODEL §4](../docs/MODEL.md#4-精确性链条) | [P0043](p0043-swa-attention-sublayer-closure.md) 已获人工审议的参照阶段 |
| `df::attn::swa_sublayer` 纯 SWA Attention 子层生产 scalar | [SWA_SUBLAYER §4](../docs/SWA_SUBLAYER.md#4-c-生产接口与存储)；覆盖边界见 MODEL §4 | [P0043](p0043-swa-attention-sublayer-closure.md) 已审生产及独立干净增量 |
| `tools/ckpt_swa_sublayer.py` 与 `df_swa_sublayer_ckpt_exec` 固定层真实组合 | [SWA_SUBLAYER §5](../docs/SWA_SUBLAYER.md#5-固定层绑定与验证路由)；覆盖边界见 MODEL §4 | [P0043](p0043-swa-attention-sublayer-closure.md) 正式干净真实组合 |
| `ref/swa_attention.py` 纯 SWA 单步组合参照 | [SWA_ATTENTION](../docs/SWA_ATTENTION.md)；覆盖边界见 [MODEL §4](../docs/MODEL.md#4-精确性链条) | [P0042](p0042-swa-attention-closure.md) 已获人工审议的参照阶段 |
| `df::attn::swa_attention` 纯 SWA 单步生产 scalar | [SWA_ATTENTION §5](../docs/SWA_ATTENTION.md#5-c-生产接口与存储)；覆盖边界见 MODEL §4 | [P0042](p0042-swa-attention-closure.md) 已获人工审议的生产与独立干净增量 |
| `tools/ckpt_swa_attention.py` 与 `df_swa_attention_ckpt_exec` 固定层真实组合 | [SWA_ATTENTION §6](../docs/SWA_ATTENTION.md#6-固定层绑定与验证路由)；覆盖边界见 MODEL §4 | [P0042](p0042-swa-attention-closure.md) 正式干净真实组合 |
| `ref/rope.py` 固定双配置频率与正逆旋转参照 | [ROPE](../docs/ROPE.md)；覆盖边界见 [MODEL §4](../docs/MODEL.md#4-精确性链条) | [P0040](p0040-rope-closure.md) |
| `df::core::rope_qkv` / `rope_attention_inverse` 生产 scalar | [ROPE §3～§4](../docs/ROPE.md#3-参照与生产接口)；覆盖边界见 MODEL §4 | [P0040](p0040-rope-closure.md) |
| `ref/sparse_attention.py` 单 query 无状态稀疏注意力参照 | [SPARSE_ATTENTION](../docs/SPARSE_ATTENTION.md)；覆盖边界见 MODEL §4 | [P0041](p0041-sparse-attention-closure.md) 参照阶段 |
| `df::attn::sparse_attention` 生产 scalar | [SPARSE_ATTENTION §4](../docs/SPARSE_ATTENTION.md#4-生产接口工作区与失败)；覆盖边界见 MODEL §4 | [P0041](p0041-sparse-attention-closure.md) 生产阶段 |
| `tools/ckpt_sparse_attention.py` 与 `df_sparse_attention_ckpt_exec` 固定层 sink 真实权重组合 | [SPARSE_ATTENTION §5](../docs/SPARSE_ATTENTION.md#5-固定层-sink-绑定与知识路由)；覆盖边界见 MODEL §4 | [P0041](p0041-sparse-attention-closure.md) 已提交干净增量 |
| `ref/formats.py`、`ref/dequant.py` | [QUANT §2～§5](../docs/QUANT.md#2-位模式与零符号) | [P0006](p0006-ref-format-oracle.md) |
| `ref/mhc.py` mHC/RMSNorm 参照与受控子层接线 | [MHC](../docs/MHC.md)；覆盖边界见 [MODEL §4](../docs/MODEL.md#4-精确性链条) | [P0035](p0035-mhc-rmsnorm-oracle.md) |
| `df_core` mHC/RMSNorm 生产 scalar | [MHC §6](../docs/MHC.md#6-生产-c-scalar)；覆盖边界见 [MODEL §4](../docs/MODEL.md#4-精确性链条) | [P0036](p0036-mhc-rmsnorm-scalar.md) |
| `ref/fp8_linear.py` 单 token FP8 矩阵参照 | [COMPUTE §9](../docs/COMPUTE.md#9-单-token-fp8-矩阵投影)；覆盖边界见 MODEL §4 | [P0038](p0038-attention-projection-closure.md) |
| `ref/attention_projection.py` RoPE 前 Q/共享 KV 参照 | [ATTENTION_PROJECTION](../docs/ATTENTION_PROJECTION.md)；覆盖边界见 MODEL §4 | [P0038](p0038-attention-projection-closure.md) |
| `ref/bf16_grouped_linear.py` BF16 分组收缩参照 | [ATTENTION_PROJECTION §7～§8.1](../docs/ATTENTION_PROJECTION.md#71-独立分组收缩)；覆盖边界见 MODEL §4 | [P0039](p0039-attention-output-projection-closure.md) 参照阶段 |
| `ref/attention_output_projection.py` 输出投影组合参照 | [ATTENTION_PROJECTION §6～§8.1](../docs/ATTENTION_PROJECTION.md#6-输出投影输入分组与输出)；覆盖边界见 MODEL §4 | [P0039](p0039-attention-output-projection-closure.md) 参照阶段 |
| `df::core::bf16_grouped_linear` BF16 分组生产 scalar | [ATTENTION_PROJECTION §7～§8](../docs/ATTENTION_PROJECTION.md#71-独立分组收缩)；覆盖边界见 MODEL §4 | [P0039](p0039-attention-output-projection-closure.md) 生产阶段 |
| `df::core::attention_output_projection` 输出投影生产 scalar | [ATTENTION_PROJECTION §8](../docs/ATTENTION_PROJECTION.md#82-c-生产接口与容量)；覆盖边界见 MODEL §4 | [P0039](p0039-attention-output-projection-closure.md) 生产阶段 |
| `tools/ckpt_attention_output_projection.py` 与 `df_attention_output_projection_ckpt_exec` 固定层真实权重组合 | [MODEL §4](../docs/MODEL.md#4-精确性链条)；操作约束见 [BUILD §7](../docs/BUILD.md#7-测试清单) | [P0039](p0039-attention-output-projection-closure.md) |
| `df::quant::fp8_linear` 单矩阵生产 scalar | [COMPUTE §9.3](../docs/COMPUTE.md#93-c-接口存储与失败)；覆盖边界见 MODEL §4 | [P0038](p0038-attention-projection-closure.md) |
| `df::core::attention_projection` RoPE 前投影生产 scalar | [ATTENTION_PROJECTION §4](../docs/ATTENTION_PROJECTION.md#4-c-生产接口)；覆盖边界见 MODEL §4 | [P0038](p0038-attention-projection-closure.md) |
| `tools/ckpt_attention_projection.py` 与 `df_attention_projection_ckpt_exec` 固定层真实权重组合 | [MODEL §4](../docs/MODEL.md#4-精确性链条)；操作约束见 [BUILD §7](../docs/BUILD.md#7-测试清单) | [P0038](p0038-attention-projection-closure.md) |
| `ref/ffn.py` FFN 子层组合参照 | [FFN](../docs/FFN.md)；覆盖边界见 [MODEL §4](../docs/MODEL.md#4-精确性链条) | [P0037](p0037-ffn-sublayer-closure.md) |
| `df_core` FFN 子层生产 scalar | [FFN §4](../docs/FFN.md#4-c-生产接口)；覆盖边界见 [MODEL §4](../docs/MODEL.md#4-精确性链条) | [P0037](p0037-ffn-sublayer-closure.md) |
| `tools/ckpt_ffn.py` 固定层真实权重组合 | [MODEL §4](../docs/MODEL.md#4-精确性链条)；操作约束见 [BUILD §7](../docs/BUILD.md#7-测试清单) | [P0037](p0037-ffn-sublayer-closure.md) |
| `df_quant` codec 与给定 scale 反量化 | [QUANT §6～§7](../docs/QUANT.md#6-生产-c-codecsrcquant) | [P0010](p0010-quant-scalar-baseline.md)、[P0011](p0011-quant-dequant-scalar.md) |
| `ref/compute.py` | [COMPUTE](../docs/COMPUTE.md) | [P0012](p0012-expert-grouped-dot-oracle.md) |
| `ref/fp8_compute.py` | [COMPUTE §8](../docs/COMPUTE.md#8-fp8-块缩放单输出点积)；覆盖边界见 [MODEL §4](../docs/MODEL.md#4-精确性链条) | [P0027](p0027-fp8-grouped-dot-oracle.md) |
| `df_quant` FP8 块缩放单输出点积 | [COMPUTE §8.5](../docs/COMPUTE.md#85-生产-c-scalar)，上一级与覆盖边界见 [MODEL §4](../docs/MODEL.md#4-精确性链条) | [P0028](p0028-fp8-grouped-dot-scalar.md) |
| `df_quant` 专家分组点积 | [COMPUTE §6](../docs/COMPUTE.md#6-生产-c-scalarsrcquant) | [P0013](p0013-expert-grouped-dot-scalar.md) |
| `ref/act_quant.py` | [ACTQUANT](../docs/ACTQUANT.md) | [P0014](p0014-act-quant-oracle.md) |
| `ref/expert.py` | [EXPERT](../docs/EXPERT.md) | [P0020](p0020-expert-oracle.md) |
| `ref/shared_expert.py` | [EXPERT §7](../docs/EXPERT.md#7-单-token-fp8-共享专家)；覆盖边界见 [MODEL §4](../docs/MODEL.md#4-精确性链条) | [P0029](p0029-shared-expert-oracle.md) |
| `df_quant` FP8 共享专家生产 scalar | [EXPERT §7.3](../docs/EXPERT.md#73-生产-cpu-scalar)；覆盖边界见 [MODEL §4](../docs/MODEL.md#4-精确性链条) | [P0030](p0030-shared-expert-scalar.md) |
| `ref/router.py` 与合成专家接口 | [ROUTER](../docs/ROUTER.md)；[MODEL §4](../docs/MODEL.md#4-精确性链条) 的主干路由与接口边界 | [P0023](p0023-router-oracle.md) |
| `df_core` 主干 router 与生产专家接口 | [ROUTER §6](../docs/ROUTER.md#6-生产-cpu-scalar)；[MODEL §4](../docs/MODEL.md#4-精确性链条) 的生产路由边界 | [P0024](p0024-router-scalar.md) |
| `ref/moe.py` routed 分支与多专家聚合 | [MOE](../docs/MOE.md)；覆盖边界见 [MODEL §4](../docs/MODEL.md#4-精确性链条) | [P0025](p0025-routed-branch-oracle.md) |
| `df_core` routed 分支生产 scalar | [MOE §5](../docs/MOE.md#5-生产-cpu-scalar)；覆盖边界见 [MODEL §4](../docs/MODEL.md#4-精确性链条) | [P0026](p0026-routed-branch-scalar.md) |
| `ref/full_moe.py` 主干完整 MoE 参照与合流验证 | [MOE §6](../docs/MOE.md#6-单-token-完整-moe-参照)；覆盖边界见 [MODEL §4](../docs/MODEL.md#4-精确性链条) | [P0031](p0031-full-moe-oracle.md) |
| `df_core` 主干完整 MoE 生产 scalar | [MOE §7](../docs/MOE.md#7-完整-moe-生产-cpu-scalar)；覆盖边界见 [MODEL §4](../docs/MODEL.md#4-精确性链条) | [P0032](p0032-full-moe-scalar.md) |
| `df_quant` 单行动态激活量化 | [ACTQUANT §7](../docs/ACTQUANT.md#7-生产-c-scalarsrcquant) | [P0017](p0017-act-quant-scalar.md) |
| `tools/ckpt_inventory.py` | [MODEL §2](../docs/MODEL.md#2-结构与格式) 的 [ckpt] 事实 | [P0016](p0016-checkpoint-inventory.md) |
| `tools/ckpt_expert.py` | [MODEL §4](../docs/MODEL.md#4-精确性链条) 的真实权重选定行验证边界；[BUILD §7](../docs/BUILD.md#7-测试清单) 的操作约束 | [P0018](p0018-checkpoint-expert-consumption.md) |
| `df_quant` 专家线性层 | [COMPUTE §7](../docs/COMPUTE.md#7-单-token-专家线性层) | [P0019](p0019-expert-linear-scalar.md) |
| `tools/ckpt_linear.py` | [MODEL §4](../docs/MODEL.md#4-精确性链条) 的完整 w1 验证边界；[BUILD §7](../docs/BUILD.md#7-测试清单) 的操作约束 | [P0019](p0019-expert-linear-scalar.md) |
| `df_quant` SwiGLU bridge | [EXPERT §5](../docs/EXPERT.md#5-生产-swiglu-bridge) | [P0021](p0021-swiglu-bridge-scalar.md) |
| `df_quant` 完整 FP4 专家 | [EXPERT §6](../docs/EXPERT.md#6-生产完整专家) | [P0022](p0022-expert-scalar.md) |
| `tools/ckpt_expert_mlp.py` | [MODEL §4](../docs/MODEL.md#4-精确性链条) 的固定专家完整三矩阵边界；[BUILD §7](../docs/BUILD.md#7-测试清单) 的操作约束 | [P0022](p0022-expert-scalar.md) |
| `tools/ckpt_shared_expert.py` | [MODEL §4](../docs/MODEL.md#4-精确性链条) 的固定共享专家完整三矩阵边界；[BUILD §7](../docs/BUILD.md#7-测试清单) 的操作约束 | [P0033](p0033-checkpoint-shared-expert.md) |
| `tools/ckpt_full_moe.py` | [MODEL §4](../docs/MODEL.md#4-精确性链条) 的固定层完整 MoE 真实 checkpoint 边界；[BUILD §7](../docs/BUILD.md#7-测试清单) 的操作与运行成本约束 | [P0034](p0034-checkpoint-full-moe.md) |

复现命令与 CTest 入口见 [BUILD §7](../docs/BUILD.md#7-测试清单)。尚未立项：同契约计算快路径、K-E1/K-E2 参照、SIMD/CUDA 与官方 GPU parity。

## 其他入口与阻塞

- **构建**：CPU-only，仅 ENV-A（[BUILD §1](../docs/BUILD.md#1-支持环境)）；CUDA 未接入，不解除 P0005 的探针构建阻塞。
- **硬件**：契约见 [HARDWARE](../docs/HARDWARE.md)、[D0004](decisions/d0004-gpu-p2p-support.md)；整机资格与性能阈值缺目标机证据。
- **工程缺口**：bench 工作流待定，CI 未接线。
