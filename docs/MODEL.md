# MODEL.md — DeepSeek-V4.1-Flash 模型事实

**本页是模型事实的单一引用源。** 其他文档、代码注释、AGENTS.md 引用模型数字时一律指向本页，不得另立数字。

**来源标记**：
- **[卡]** HF 模型卡 · **[cfg]** 官方 `config.json` · **[代码]** 官方 `inference/` 参考实现（repo commit `93cb8a5`，本地镜像 `third_party/reference/`，见其 PROVENANCE.md）· **[报告]** 官方技术报告 arXiv:2609.19969 · **[ckpt]** 官方 checkpoint 实测：HF 快照 `2cba9e42`（48 shard），经 `tools/ckpt_inventory.py` 解析全部 shard 头部并扫描全部张量的原始编码（方法与命令见 [BUILD §7](BUILD.md#7-测试清单)）· **[算]** 推导算术（附式可复核）· **[待]** 待确认（附途径）
- 权威序：代码 > 报告 > 模型卡（三者冲突时以代码为准并在此页标注）；checkpoint 的存储 dtype、shape 与字节数以 [ckpt] 为准

---

## 1. 概览

| 项 | 值 | 来源 |
| --- | --- | --- |
| 架构 | `DeepseekV41ForCausalLM`；**CED = Causal Encoder-Decoder**：40 层 = 20 层因果编码器（0–19）+ 20 层解码器（20–39），解码器全局 KV 由编码器末层隐状态投影产生（详见 §2.8） | [卡][报告][代码] |
| 参数 | backbone 552B + **Engram 条件记忆 196B = 总 748B**；激活 prefill 8B / decode 16B（构成见 §2.8） | [卡][报告] |
| 层数 / hidden | 40 / 5120；词汇表 129280 | [cfg] |
| 注意力 | 64 头 × head_dim 512（qk_rope 64）；KV 为 MQA 式共享 latent；q_lora 1280 / o_lora 1024 / **o_groups 8（块对角分组，见 K-A4）** | [cfg][代码] |
| 稀疏索引器 | index_n_heads 32 / index_head_dim 128 / index_topk 512 | [cfg] config.json:34–36；[代码] model.py:507–515 |
| 上下文 | YaRN 外推至 1,048,576（训练长度与分层位置参数见 §2.4.1）；4K→1M decode FLOPs 仅增约 1/4 | [卡][cfg][报告] |
| MoE | 每层 1 共享专家 + 384 路由专家（激活 6）；moe_intermediate 2304；专家张量共 47,232 个（backbone 46,080 + DSpark 1,152） | [cfg][代码][ckpt] |
| 残差流 | **mHC 超连接：4 份并行残差拷贝（hc_mult 4）+ Sinkhorn 平衡的 4×4 混合矩阵（hc_sinkhorn_iters 20）——推理期每 token 每子层都执行，非训练专用**（详见 §2.8） | [代码][报告] |
| 投机解码 | DSpark：3 个 nextn 层（40–42），各带 128 专家 MoE（激活 3）、SWA 128；Markov 头 rank 256；block size 5；noise token 128799 = `<｜System｜>` 特殊 token（详见 §2.7） | [cfg][代码] |
| 多模态 | 32 层 ViT（hidden 1024，patch 14，≤1024 image tokens），权重 BF16；视觉塔与 aligner 独占 shard 1，图像分隔嵌入 `image_start/end/newline` 在 shard 2；kernel 见 K-V1 | [cfg][代码][ckpt] |

## 2. 结构与格式

### 2.1 权重分量格式表

格式列是 checkpoint 的存储 dtype；运行时 dtype 不同者在格式列注明。

| 分量 | 格式 | 规模 | 来源 |
| --- | --- | --- | --- |
| 路由专家 w1/w2/w3（backbone + DSpark 层） | **E2M1 以 int8 打包**（`[out, in/2]`，沿 K 每字节 2 值）+ **UE8M0 scale `[out, in/32]`**（即 MXFP4 权重结构）；运行时视为 `float4_e2m1fn_x2` | 557,171,343,360 个 FP4 值 → **296.00 GB**（打包权重 278.59 + scale 17.41） | [ckpt]；[代码] convert.py:174–181、config `expert_dtype: fp4` |
| **Engram 两张表**（层 1、14） | **FP8 E4M3 `[rows, 256]` + E8M0 scale `[rows, 8]`**；行数 384,006,168 / 384,016,682 | **202.76 GB，占 checkpoint 39.7%**；各与本层 `engram.wkv`、`q/k_weight` 同在 shard 47/48，两 shard 不含其他张量 | [ckpt]；[cfg]；[代码] model.py:307 |
| 注意力 wq_a/wq_b/wkv/wo_a/wo_b、共享专家、indexer.wq_b、engram.wkv、mtp.main_proj | FP8 E4M3 + UE8M0，块 32×32；`wo_a` 由转换器反量化为 BF16 后运行 | 7.41 GB | [ckpt]；[代码] convert.py:157–173 |
| indexer.wk/weights_proj/k_norm、compressor wkv/wgate/norm、engram q/k_weight、embed/head、markov embed/head、confidence proj、视觉塔、aligner、各 RMSNorm | BF16；compressor wkv(r>1)/wgate、head、markov head、confidence proj 与视觉塔 RMSNorm 运行时构造为 FP32，加载时拓宽 | 3.95 GB | [ckpt]；[代码] model.py:444–448,1005–1006,1092；vision.py:28 |
| hc_\*、attn_sink、gate.bias/bias_vl | FP32 | 42,307,282 元素（0.17 GB） | [ckpt] |
| 运行时激活 | FP8 E4M3 dynamic + UE8M0 | — | [cfg] |

**全量编码扫描** [ckpt]：E4M3 与 E8M0 中没有 NaN 编码，BF16 与 FP32 中没有 NaN/Inf。E8M0 scale 编码范围 109–128（2^−18～2^1），其中路由专家 scale 为 115–128。路由专家的 E2M1 码点 8（负零）共 32,765,814,399 个，占全部 FP4 值的 5.88%，与码点 0（32,766,317,383 个）数量相当，因此 [QUANT §2](QUANT.md#2-格式与位模式) 所述 `ref/` 与官方 FP4_TABLE 的零符号差异在真实权重中普遍出现。DSpark 层的 `gate.bias`/`bias_vl` 全为 +0。

### 2.2 体积核算与内存预算

checkpoint 总量 **510.29 GB / 48 shard** [卡][ckpt]；分解：专家 FP4 296.00 + engram 表 202.76 + 其余 FP8 7.41 + BF16 3.95 + FP32 0.17 = 510.29 GB，与 index 的 `total_size`（510,286,023,000 字节）逐字节相等 [ckpt]

**[算] 分层预算的硬事实**：专家 296.0GB + engram 202.8GB = **498.8GB，500GB RAM 上仅余约 1.2GB，装不下系统与其余常驻项** →
- 非专家热路径（FP8+BF16 ≈11.4GB）全部常驻 VRAM，无压力；
- **NVMe 兜底是必需**，或 engram 行级缓存（每 token 仅 24 行×2 层 ≈ 12.7KB 随机读，行访问呈 Zipf 分布，热点行缓存可行性是 bench 议题）；
- VRAM 预算（160/192/320/384GB）对 296GB 专家热集分层不变。

### 2.3 数值格式速查（`src/quant/` 规格）

位模式、特殊值、FP32 运算与 BF16 舍入契约见 [QUANT.md](QUANT.md)；格式 oracle 不替代生产 `src/quant` 或 GPU/kernel parity 验收。

| 格式 | 关键性质 |
| --- | --- |
| E2M1 | 幅值 {0,.5,1,1.5,2,3,4,6}；**×2 → 精确整数 {0,1,2,3,4,6,8,12}** → int8 数据通路位精确映射（IMMA/dp4a/VNNI）的根本依据 [算]；积 ≤12×127，32 项累加 ≤48,768，int32 无溢出 [算] |
| UE8M0 | 8 位纯指数；折出点积为精确指数运算 [算] |
| E4M3 | →BF16 精确；sm120 原生 TC，sm80 需反量化或 int8 格映射 |
| KV 双格式 | **主 KV：E2M1 + E4M3 scale/16ch（RoPE 之后量化）**；**索引 K：E2M1 + UE8M0 scale/32ch（MXFP4）**；SWA KV：FP8 E4M3 + UE8M0/32 [代码] |
| 参考实现注记 | 官方专家路径把 FP4 经 FP32 转为 FP8 参与 GEMM，再对累加值应用 scale；KV 的 inplace 量化回写输入 dtype，不可总括为所有 FP4 路径先反量化到 BF16。索引 QK 与专家 GEMM 的整数格改写须另行验证运算顺序、舍入与 parity，格式解码精确不单独证明计算等价 | [代码] kernel.py:167–172、538–553；详见 [QUANT §4](QUANT.md#4-给定-scale-的反量化) |

### 2.4 KV cache（890 B/token 精确分解，已验证）

全局持久 KV 仅由 4 个 kv_source 层产生 [代码]：编码器 3 层（2/8/14，ratio 2，每 2 token 压成 1 latent）+ 解码器 1 层（20，ratio 1）= **每 token 2.5 个 latent**。

| 项 | 每 latent 字节 | 说明 |
| --- | --- | --- |
| 主 KV 数据 | 512 × 0.5 = 256 B | E2M1 |
| 主 KV scale | 512/16 = 32 × 1 = 32 B | E4M3 |
| 索引 K 数据 | 128 × 0.5 = 64 B | E2M1 |
| 索引 K scale | 128/32 = 4 × 1 = 4 B | UE8M0 |
| **小计** | **356 B** | ×2.5 latent/token = **890 B/token 整** [算，与官方数字精确吻合] |

- 1M 上下文全局 KV ≈ 0.93 GB [算]；890B 为渐近值（ratio-2 尾部不完整组存 fp32 状态）[代码]
- **SWA KV 不持久**：40 层各一个 128 槽 FP8 环形缓冲；生产中 SWA 重放缓存驻留主机 DRAM（~10%，分钟级 TTL），全局 KV 持久 ≥72h [报告]
- **compress_ratios 精确值（43 项 = 40 backbone + 3 DSpark，假设已证实）**：`[0,0] + [2]×18 + [1]×20 + [0,0,0]`；层 0-1 纯 SWA，2-19 每 2→1，20-39 每 1→1，40-42（DSpark）纯 SWA [代码]
- Compressor：r>1 用可学习 softmax 门池化（fp32 计算），r=1 退化普通投影；位置配置见 §2.4.1；decode 不完整组缓存在 kv_state/score_state [代码]
- 注意力输出做**逆 RoPE**（缓存保持已旋转共享形态）；可学习 attn_sink [代码]

#### 2.4.1 RoPE 位置配置

以下为固定模型配置及源码分支，不是 CPU/GPU 数值等价或长文质量测量。参数来自 `third_party/reference/inference/config.json:21–22,29–33,51–52`，选择与消费来自 `model.py:368–406,680–707,752–781`。[cfg][代码]

| 配置 | 层条件 | theta | original_seq_len | factor / beta_fast / beta_slow |
| --- | --- | --- | --- | --- |
| 基础 | compress_ratio=0（层映射见上文） | 10000 | 0，关闭 YaRN | 不参与计算 |
| YaRN | compress_ratio>0 | 160000 | 65536 | 16 / 32 / 1 |

每层先选择一套频率，供该层 Q、SWA KV、存在时的压缩 latent 及 attention 输出逆旋转使用；不是只为压缩 KV 更换 theta。旋转维度见 §1，相邻元素配对且只作用于向量尾部；压缩组 j 的 latent 取组首位置 `j*compress_ratio`，不是缓存槽号。官方 `max_seq_len` 为运行期容量，模型上下文上限见 §1；频率生成和 CPU 舍入契约另行定义。[代码]

### 2.5 CSA2 = Compressed Sparse Attention 2

每层静态指派三模式之一 [报告][代码]：

| 模式 | 层 | 行为 |
| --- | --- | --- |
| **Full** | [2,8,14,20]（= kv_source ∩ index_source） | 自跑 Compressor 产 latent + 从 latent 投影索引 K + 跑 indexer 选 top-512 |
| **Reindex** | [24,28,32,36] | 复用共享 main KV 与索引 K，仅算自己的索引 Q 重打分，**只在候选池内检索** |
| **Reuse** | 其余 compress_ratio>0 层 | 直接复用最新 top-512 索引 |

- 层分组：编码器 2-19 为 3 组×6 层（组首 Full + 5 Reuse）；解码器 20-39 为 5 组×4 层（首组 1 Full + 3 Reuse，后 4 组 1 Reindex + 3 Reuse）[报告]
- **层级稀疏索引器**：层 20（candidate_source）块级候选 = top-2048 块 × 块 8 = **16,384 候选位置**（含 query 的不完整块强制 pin）；Reindex 层仅在池内检索 → **索引成本与上下文长度无关** [报告][代码]
- Indexer 打分：fp4 化 Q 与共享索引 K einsum → `relu` → 乘 `weights_proj(x)`（32 头加权求和）；压缩组仅在 query 越过其最后 token 后可见；topk 后按位置重排 [代码]
- 主注意力：拼接 `[SWA 128; 全局 top-512]` 一次核调用，**每 query 最多 640 个 KV**；在线 softmax + 无效槽置零 + attn_sink [代码]

### 2.6 Engram 条件记忆（层 1、14；K-G1 规格）

两个模块各置于层 1/14 的块 attention 之前；表格式与规模见 §2.1，内存预算与预取议题见 §2.2。规格来源 `inference/engram.py` + `model.py` [代码]，每 token 流程：

**① 压缩词表映射**（129,280 → 99,092 类）：token 逐个 decode 后归一化，同归一化结果的 token 折叠为同类（`" The"`/`"the"`/`"THE"` 同哈希）。归一化链：NFKC → NFD → StripAccents → Lowercase → 空白折叠（`[ \t\r\n]+` → 单空格）→ 孤空格经私用区哨兵 `\ue000` 保护 → Strip → 还原；含 U+FFFD 的部分字节 token 以原始 token 串为键；归一化后为空回退原文。按首次出现顺序编号。
**不变量 [代码]**：所有哈希乘子由压缩词表大小推导（int64 防溢出界同样依赖它），不一致会**静默重排整张表**——官方在初始化 assert 锁定；本引擎的 `token_map` / `multipliers` / `primes` 三表必须在 pack 时预生成并与之逐位一致。

**② 乘子**：每（层 × 回看阶）一个；RNG 种子 `10007 × layer_id`（各层哈希不同）；在 `[0, int64max/V/2)` 均匀采样后 ×2+1（恒奇，`token × multiplier` 不溢出 int64）。

**③ 素数桶**：每（阶 × 头）一个独立素数，从 15,999,999（`engram_vocab_size−1`）向上按序抽取、跨层全局不重复 → 桶区间互斥。每层 3 阶 × 8 头 = 24 段；两表行数 384,006,168 / 384,016,682 恰为各自 24 个素数之和（差 10,514 = 第二层续抽所致）[算，交叉验证 ✓]。

**④ 哈希构造**：压缩 id 序列上，每位置回看 0..3 共 4 个 token；越界或遇 **DEAD（−1，图像 span 掩码）** 即阻断（阻断累积——n-gram 不跨图像 span 与序列起点）；阻断位填 pad 的压缩 id。`rolling = XOR(token × multiplier)`，第 i 步后的 rolling 即 (i+1)-gram 哈希 → `mod` 该（阶, 头）素数 → `+` 段偏移 = 表行号。输出 `[B, L, 2 层, 24 列]`。

**⑤ 状态**：官方以压缩 id 缓存 `[B, max_seq_len]` int64 跨 prefill/decode 维护。引擎连续单 token 供行器 `EngramLookup` 保留最近三个压缩 id（含 DEAD），足以生成当前 2/3/4-gram；两层行读取成功后一起推进。三表由 `tools/gen_engram_tables.py` 离线生成，运行时直接读取 `DFENGR01` 工件，供行与消费接缝见 [BLOCK §3](BLOCK.md#3-engram-消费)。[代码]

**⑥ 消费**（model.py）：24 行 × 256 维 FP8 反量化（每行 264B）→ `wkv` 投影 key(4×5120) + value(5120) → 门 `sigmoid(copysign(sqrt(clamp(|归一化点积|,1e-6)), dot))` → `h + gate·value` 广播到 4 份残差。

### 2.7 DSpark 投机解码

- 3 个 DSpark 块（层 40-42），纯 SWA 128 滑窗；各自 128 专家 MoE top-3 [代码]
- mtp.0 带 `main_proj`（拼接主干 37/38/39 层注意力输入、对 hc 4 份取均值）[代码]
- **起草**：输入 `[真实token, noise×4]`（noise=128799=`<｜System｜>`，不携带信息）；5 个草稿位一次并行前向，注意 `[128 环形窗 + 块内 5]`，**块内无因果掩码**；forward_head 逐位加 Markov bigram 偏置后采样，产出 1+5=6 个 id [代码]
- **验证**：confidence head（fp32）预测逐位置条件接受概率 → 前缀存活率 → 调度器结合引擎吞吐曲线动态选验证长度 [报告]；**验证/调度循环不在仓库**（见 §2.9）
- 训练时机：预训练后单独阶段训练，backbone 冻结（与 V3 MTP 不同）[报告]

### 2.8 CED 与 mHC（残差流）

**CED** [报告式(1)+代码]：
- 解码器（21-39）全局 KV 不由自身隐状态产生：层 20 的 Compressor 从编码器末层隐状态产 latent，经 `shared_attn.compress_kv` 供全部解码层复用（代码实现为共享一份；报告通式为逐层 W^KV_l 投影，以代码为准）
- **prefill：多数 token 只跑前 20 层（≈8B 激活），后 20 层全局 KV 由投影获得；仅 prompt 末 128 token 过解码器层（Decoder SWA Bounded Replay）→ prefill 计算近似减半**（面向 input-heavy agent 负载）[报告]
- decode：每 token 走全部 40 层。激活核算 [算]：每层 ≈376.6M（注意力 126.6M + MoE 247.7M + gate/hc 2.5M）×40 ≈15.1B + embed/head 1.32B ≈ **16B** ✓
- Engram 196B 与 DSpark 层不计入激活参数（稀疏查表 / 仅投机时运行）[代码]

**mHC（mega hyper-connections）** [代码+报告]：
- 残差流为 4 份并行拷贝（`h.unsqueeze(2).repeat(1,1,4,1)`）
- 每子层由 `hc_mixes` 一次投影导出 pre（sigmoid+eps）/ post（2·sigmoid）/ comb（4×4）系数；**comb 经 Sinkhorn 20 次行列归一化为双随机矩阵——kernel.py 中实现在推理路径上，每 token 每子层执行**；系数被下一子层消费（Single-Pass）；生产融合为 Mega-mHC 单核
- 主干 RMSNorm 与 `hc_mixes` 的 `norm_eps = 1e-20`，拆分/Sinkhorn 的 `hc_eps = 1e-6`；前者由配置覆盖类默认值，不得以两者相同处理。[cfg][代码] `inference/config.json:23,42`、`model.py:927,933–937,953,955`。

### 2.9 参考实现与生产引擎的差异（本项目的实现风险项）

官方 `inference/` 自述"可读参考实现，非生产引擎"。**以下特性只有报告描述、没有参考代码**，是本引擎需要自行设计并最先 bench 验证的项：

1. **编码器-only prefill**（参考实现对 prefill 也跑满 40 层）
2. **SWA Bounded Replay**（编码器侧前缀重放 + 解码器侧末 128 token 重放；含主机 DRAM 池与 TTL 语义）
3. **DSpark 置信度调度验证循环**（仓库只有 draft 前向 + confidence 打分）

## 3. 本项目重点 kernel 清单

编号 K-\<域>\<序>；parity 参照必须来自 §4 链条的上一级。**[R]** = 无参考代码，规格来自报告（对应 §2.9）。

### 3.1 格式编解码（`src/quant/`）

| 编号 | 内容 | parity 参照 |
| --- | --- | --- |
| K-Q1 | E2M1 ⇄ int8 整数格（LUT、nibble 打包/展开，沿 K 每字节 2 值） | `ref/`（与官方 convert.py 逐位一致，E2M1 码点 8 除外：本仓解码为负零，官方 FP4_TABLE 为正零，见 [QUANT §2](QUANT.md#2-格式与位模式)） |
| K-Q2 | UE8M0 / E8M0 指数应用与折叠 | 逐元素 scale 应用对照 [QUANT](QUANT.md) 的格式/反量化参照；点积 scale 折叠须按计算契约另验（见 §4） |
| K-Q3 | E4M3 ⇄ BF16；KV 双 scale 变体（主 KV E4M3/16、索引 K UE8M0/32、SWA FP8/32） | 格式转换与逐元素反量化对照 `ref/formats.py`、`ref/dequant.py`（[QUANT](QUANT.md)） |

### 3.2 专家路径（`src/kernels/`）

| 编号 | 内容 | 备注 |
| --- | --- | --- |
| K-E1 | sm80 W4A16：E2M1 飞行反量化→BF16 分组 GEMV/GEMM（6 专家 ×3 矩阵 ×5120×2304） | decode 默认路径 |
| K-E2 | sm80 W4A8-int8：整数格 IMMA m16n8k16.s8 + 每 32K UE8M0 epilogue | prefill/批量；quality_gate 门禁，默认关 |
| K-E3 | sm120 原生块缩放 FP4 MMA | 与 K-E1 端到端贪心一致锁 |
| K-E4/K-E5 | sm120 原生 FP8 / sm80 FP8→BF16 反量化 GEMM（注意力、共享专家、engram.wkv、main_proj） | |
| K-E6 | cpu AVX-512 VNNI `vpdpwssd` 整数格（NUMA 亲和） | RAM 层专家 |
| K-E7 | 共享专家 + DSpark 128 专家小 MoE（K-E1/E2/E3 缩幅复用；共享专家为 FP8 权重） | |

### 3.3 注意力（`src/attn/`）

| 编号 | 内容 | 备注 |
| --- | --- | --- |
| K-A1 | Indexer：fp4 Q × 共享索引 K（可用 K-E2 同款格映射）→ relu → 32 头加权 → top-512；Full/Reindex/Reuse 三模式；候选池 16,384 限制 | 规格全确定 |
| K-A2 | 主稀疏注意力：`[SWA 128; 全局 512]` 拼接、每 query ≤640 KV、在线 softmax、attn_sink、无效槽、逆 RoPE、**内联 KV 双格式反量化** | |
| K-A3 | Compressor：softmax 门池化（fp32）、theta 160000 RoPE、decode 部分组状态 | |
| K-A4 | 投影组：wq_a/wq_b/wkv；**wo_a 块对角分组 einsum（8 组 ×4096→1024）+ wo_b 跨组混合**——需分组 GEMM，勿按普通 Linear 处理 | 代码注释明示 fp8 分组 GEMM 可省半内存 |
| K-A5 | SWA 128 槽环形缓冲（40 层）+ FP8 量化（RoPE 后）；**[R] Bounded Replay（编码器/解码器两侧）** | |

### 3.4 mHC 残差（`src/core/`，新增域）

| 编号 | 内容 |
| --- | --- |
| K-H1 | mHC 混合：hc_mixes 投影 → pre/post 门 + 4×4 Sinkhorn(20 迭代) 双随机化，每 token 每子层；生产形态 Mega-mHC 融合单核。与所有子层耦合 |

### 3.5 路由（`src/core/`）

| 编号 | 内容 |
| --- | --- |
| K-R1 | **精确算式**：gate 全 fp32 → linear → sqrt(softplus) → `(scores+bias).topk(6)`（**bias 只选不缩放**；图像 span 用 bias_vl）→ 权重取未加 bias 的分 → 被选 6 个内归一化（防零 1e-20）→ ×1.5；专家内 swiglu_limit=10 钳位（up ±10 / gate ≤10，为低精度激活保范围）。sqrt(softplus) 与 topk+gather 的融合实现是 kernel 点 |

[代码] `inference/config.json:14–19` 固定主干专家数、激活数、打分函数及路由缩放；`model.py:67,811` 的 gate 温度默认 1.0，发布配置未覆盖；`model.py:824–825` 启用被选专家内归一化。`F.softplus` 默认 beta=1、threshold=20，严格在 `input*beta>threshold` 时返回线性值（[PyTorch 算子说明](https://docs.pytorch.org/docs/2.13/generated/torch.nn.functional.softplus.html)），否则为 `ln(1+exp(beta*x))/beta`；说明不规定 FP32 算法或设备逐位行为。gate 权重为 BF16、两种选择 bias 为 FP32（[ckpt]，P0016 的头部清单与 `tools/ckpt_inventory.py`）。CPU 分阶段舍入、确定性选择和失败契约见 [FFN §1](FFN.md#1-路由)。

### 3.6 Engram 检索（`src/attn/` 子模块）

| 编号 | 内容 |
| --- | --- |
| K-G1 | Engram 检索：完整编码与哈希规格见 **§2.6**（压缩词表 → 24 素数桶 XOR 滚动哈希 → 行号）。kernel 侧 = token_map 查表 + 滚动哈希 + 24 路行取数（FP8 行 264B，反量化）+ `wkv` 投影 key(4×5120)+value(5120) + 门控 → 4 份残差；含跨 prefill/decode 的压缩 id 缓存状态（§2.6 ⑤）；生产经 RDMA 预取自主机内存（第 1 模块预取与第 1 块计算重叠）→ 本项目即 RAM/NVMe 预取设计 |

### 3.7 CED prefill（`src/prefill/`）

| 编号 | 内容 |
| --- | --- |
| K-C1 | **[R]** 编码器-only prefill：prompt 主体仅 20 层 + H_20 投影全局 KV + 末 128 token 过解码器层；与 chunked prefill、CPU-GPU 重叠合流 |

### 3.8 激活量化 / 数据搬运 / 投机（`src/aq/`、`src/platform/`、`src/spec/`）

| 编号 | 内容 |
| --- | --- |
| K-X1 | 动态激活量化 E4M3+UE8M0（sm120 原生路径）；Ampere 默认 A16；int8 变体同 K-E2 门禁 |
| K-M1 | GPU P2P 专家拉取（NVLink 或 PCIe，拓扑与资质见 [HARDWARE.md](HARDWARE.md)）、pinned staging、NVMe direct I/O（**含 engram 行预取通道**）、NUMA 本地放置、逐层 checksum |
| K-D1 | DSpark 起草前向（块内无因果掩码的 640-KV 注意力复用 K-A2 缩幅）+ **[R]** 置信度调度验证循环 |

### 3.9 视觉（`src/vision/`）

| 编号 | 内容 |
| --- | --- |
| K-V1 | 视觉塔 32 层 ViT（BF16，hidden 1024，patch 14，downsample 3）+ aligner + 图像预处理（min_pixels 295936，≤1024 image tokens）；GEMM 复用 K-E5（BF16 常规路径），无量化特殊性；图像 span 触发路由 `bias_vl`（K-R1）。规格对象：`third_party/reference/inference/{vision.py,image_processor.py}` |

## 4. 精确性链条

验证链每一级只对照上一级，不对照自身副本：官方参考实现 `third_party/reference/inference/` 给出布局与运算阶段 → Python FP32 参照 `ref/` 把官方阶段约束与本项目 `[CPU]` 选择（归约顺序、舍入、拒绝域）写成可执行规范，以 Fraction/Decimal 精确算术等独立期望验收，不调用被测 helper → 生产 C++ scalar（`src/`）与 `ref/` 逐位对照 → 下游加速路径直接对照已验证的默认 C++ scalar。格式解码正确不证明归约顺序、移动或折叠 scale、提前 BF16 或整数点积改写等价；官方 GPU 的归约、融合、cast 与 FTZ 待设备仲裁（[QUANT §10](QUANT.md#10-待设备仲裁)），不由 CPU 契约推定。

真实 checkpoint 对照是集成验证，不新增数值参照：工具从同一快照按名称、shape、dtype 与字节区间绑定选定层的原始张量（`wo_a` 转换为 BF16 后全量核验），以人工输入从规范空状态逐步驱动 `ref/` 与 C++ 生产入口，逐位比较正式结果、跨步状态与必要接缝。它验证张量绑定与布局解释正确、两侧走同一计算路径；运行方法见 [BUILD §7](BUILD.md#7-测试清单)。

[D0062](../plan/decisions/d0062-cpu-accel-verification-chain.md) 按数值影响面分流：

- **上游**：默认 C++ scalar、量化格式或权重绑定改变时，以 Python `ref/` 对照并执行受影响的真实权重 spec。
- **下游位精确（B1）**：保留原默认 scalar，以默认关闭的运行时开关直接比较 C++ 关/开。小尺寸逐位一致并核对调用线程与 worker 的 MXCSR、异常/失败路径及组级 ASan/UBSan；真实权重比较完整 logits 位模式、token 与解码文本。冻结提示词下 AB/BA 记录开关两侧性能。
- **下游非位精确（B2）**：同样保留默认关闭的 scalar 回退；以 C++ 关为参照验证最大绝对/相对误差、余弦相似度与环境/安全。冻结语料上还比较 logits/top-1、贪心 token、NLL/困惑度、needle 检索及 DSML 可解析率，并按 AB/BA 留存性能与质量。阈值由对应 kernel 工作项锁定。
- **零数值影响**：小尺寸 parity 与契约覆盖变更边界。B1、B2 和零数值影响均不重跑单线程 Python 真实权重参照或全模型推理。

**覆盖矩阵**：「真实权重对照」列给出当前可复现的 spec（[BUILD §7.7](BUILD.md#77-真实-checkpoint-离线验证)）；P0071 之前的逐组件真实权重工具已删除，更细粒度的历史记录只保留在对应工作项中。契约所在页为 [QUANT](QUANT.md)（格式、激活量化、点积与线性层）、[FFN](FFN.md)（路由至 FFN 子层）、[ATTENTION](ATTENTION.md)（投影、RoPE 与各注意力组件）、[BLOCK](BLOCK.md)（mHC、残差子层、Block 与多层）。Python 列省略 `ref/` 与 `.py`，C++ 列省略命名空间 `df::quant` / `df::core` / `df::attn` / `df::block`；「N 步」指从空状态连续推进 N 个 token。

| 组件 | Python 参照 | C++ scalar | 真实权重对照 | 主要限制 |
| --- | --- | --- | --- | --- |
| 格式与给定 scale 反量化 | `formats`、`dequant` | `codec.h`、`dequant.h` 各入口 | 全部 shard 码点扫描（§2.1），非数值对照 | 不含有损编码与 scale 生成 |
| FP8×FP4 分组点积与 FP4 专家线性层 | `compute`；线性层为 `act_quant` + `compute` 组合 | `expert_grouped_dot`、`expert_linear` | 经 `two_layer_forward`（layer.0、1）、`ratio1_full_block`（layer.20）与 `ratio1_reuse_block`（layer.20→23） | 块内与跨块顺序 R32 为 CPU 选择 |
| FP8 块缩放点积与 FP8 矩阵线性层 | `fp8_compute`、`fp8_linear` | `fp8_grouped_dot`、`fp8_linear` | 经各 spec 的注意力投影与共享专家 | N、K 须为 32 的倍数，无尾块 |
| FP8 动态激活量化 | `act_quant` | `act_quant` | 经各 spec 的线性层间接消费 | 只覆盖单行有限 BF16 输入 |
| FP4 激活量化（主 KV、索引 Q/K） | `fp4_act_quant` | `fp4_act_quant` | 经 `ratio2_full_reuse`（layer.2）与 ratio-1 各 spec（layer.20） | 混合组非穷举；重建只验代表行与定向边界 |
| 路由 | `router` | `route` | 经 `two_layer_forward`（layer.0、1）、`ratio1_full_block`（layer.20）与 `ratio1_reuse_block`（layer.20→23） | 同分规则与顺序归约不推定 `torch.topk` 或 GPU 行为 |
| FP4 routed 专家与 SwiGLU | `expert`（含 `swiglu`） | `swiglu`、`expert` | 经 `two_layer_forward`（layer.0、1）、`ratio1_full_block`（layer.20）与 `ratio1_reuse_block`（layer.20→23） | 单专家 |
| FP8 共享专家 | `shared_expert` | `shared_expert` | 经 `two_layer_forward`（layer.0、1）、`ratio1_full_block`（layer.20）与 `ratio1_reuse_block`（layer.20→23） | — |
| routed 聚合与完整 MoE | `moe`、`full_moe` | `routed`、`full_moe` | 经 `two_layer_forward`（layer.0、1）、`ratio1_full_block`（layer.20）与 `ratio1_reuse_block`（layer.20→23） | 只求值当步路由选中的专家；单进程，不含多卡归约 |
| mHC 与 RMSNorm | `mhc` | `mhc.h` 各入口 | 经 `two_layer_forward`（layer.0、1）、`ratio1_full_block`（layer.20）与 `ratio1_reuse_block`（layer.20→23） | 有限域 CPU 选择，不推定官方异常传播 |
| FFN 残差子层 | `ffn` | `ffn` | 经 `two_layer_forward`（layer.0、1）、`ratio1_full_block`（layer.20）与 `ratio1_reuse_block`（layer.20→23） | — |
| 注意力投影（RoPE 前 Q/共享 KV、BF16 分组、输出投影） | `attention_projection`、`bf16_grouped_linear`、`attention_output_projection` | 同名入口 | 经 `two_layer_forward` 与各注意力 spec | — |
| RoPE | `rope` | `rope_qkv`、`rope_attention_inverse` | 经 SWA 与压缩注意力间接消费 | 位置为样本，非全位置穷举 |
| 稀疏注意力（给定索引，含 sink） | `sparse_attention` | `sparse_attention` | 经各注意力 spec | 不含量化内联解码与索引生成 |
| SWA 注意力 | `swa_attention` | `swa_attention` | `two_layer_forward`（layer.0→1，p=65 单步） | 入口不拥有长期缓存 |
| SWA 残差子层 | `swa_sublayer` | `swa_sublayer` | `two_layer_forward`（layer.0→1，p=65 单步） | — |
| layer.0 SWA Block | `swa_block` | `swa_block` | `two_layer_forward`（layer.0→1，p=65 单步） | — |
| Engram 选行、供行与消费 | `engram_lookup`、`engram` | `EngramLookup`、`engram_consume` | `engram_lookup`（两层选中行与 BF16 反量化，5 token）；消费经 `two_layer_forward` 与 `encoder_forward` | 选行/供行在消费调用方；完整消费组合为小尺寸 parity |
| layer.1 Block | `layer1_block` | `layer1_block` | `two_layer_forward`（layer.0→1，p=65 单步） | 未绑定视觉 bias；Engram 行号显式给定 |
| 双层前向 layer.0→1 | `two_layer_forward` | `two_layer_forward` | `two_layer_forward`（layer.0→1，p=65 单步） | 未绑定视觉 bias |
| 完整解码器 layer.20→39 | `decoder_group`、`reindex_block` | `DecoderGroupSession`（内部 Full/Reindex/Reuse Block） | `decoder_forward`（layer.20→25，默认 1 步）；`ratio1_reuse_block` 保留四层对照 | 二十层小尺寸连续 parity；真实六层，固定模型形状，无跨层回滚 |
| 完整编码器 layer.0→19 | `encoder_group` | `EncoderGroupSession`（内部 ratio-2 Full/Reuse Block、Engram 与 SWA Block） | `encoder_forward`（layer.14→15，默认 3 步） | 真实权重仅 pair；全 20 层见 `encoder_group` 空 5 与 127 预填 3 步 |
| 模型加载与完整前向 | `model_io`、`model_forward`、`engram_lookup` | `ModelArtifact`、`ModelSession`、`df_model_run` | `model_runner`（真实 token 3、自动供行、全主干首步完整 logits / 贪心）；`model_io` 保留首尾抽样 | 小尺寸三步完整 parity；真实后两步为贪心回喂运行与 argmax 检查 |
| ratio-2 Compressor | `compressor` | `compressor_step` | `ratio2_full_reuse`（layer.2→3，5 步） | — |
| ratio-2 双路压缩 KV | `compressed_kv` | `compressed_kv` | `ratio2_full_reuse`（layer.2→3，5 步） | — |
| ratio-2 Full Indexer | `full_indexer` | `full_indexer` | `ratio2_full_reuse`（layer.2→3，5 步） | 不足 top-k 时全选，截断只有合成证据 |
| ratio-2 Full 压缩注意力与跨步 runtime | `compressed_attention`、`compressed_attention_runtime` | `compressed_attention`、`compressed_attention_step` | `ratio2_full_reuse`（layer.2→3，5 步） | — |
| ratio-2 Full 正式发布与 Reuse | `compressed_attention_publish`、`reuse_compressed_attention` | `compressed_attention_step_publish`、`reuse_compressed_attention` | `ratio2_full_reuse`（layer.2→3，5 步） | — |
| ratio-2 Full/Reuse Block | `ratio2_block` | 内部 `run_ratio2_block_step`、`run_ratio2_reuse_block_step` | `encoder_forward`（layer.14→15，3 步） | 真实权重仅 pair；小尺寸见 `encoder_group` |
| ratio-1 双路 KV 行 | `ratio1_kv` | `ratio1_kv` | `ratio1_runtime_chain`（layer.20→24→25，1 步） | — |
| ratio-1 索引行与候选池 Indexer | `ratio1_index_k`、`candidate_indexer` | 同名入口 | `ratio1_runtime_chain`（layer.20→24→25，1 步） | 2048 块与 512 槽截断只用合成分数，非完整 Q→N 打分 |
| Reindex Indexer | `reindex_indexer` | `reindex_indexer` | `ratio1_runtime_chain`（layer.20→24→25，1 步） | 大池裁剪只用合成分数或虚拟历史 |
| ratio-1 Full 主注意力与 runtime | `ratio1_attention`、`ratio1_attention_runtime` | `ratio1_attention`、`ratio1_attention_step` | `ratio1_runtime_chain`（layer.20→24→25，1 步）、`ratio1_full_block` | — |
| Reindex 主注意力与 runtime | `reindex_attention`、`reindex_attention_runtime` | `reindex_attention`、`reindex_attention_step` | `ratio1_runtime_chain`（layer.20→24→25，1 步） | 实际执行的大池裁剪只用零 Q、单头材料 |
| Reuse 主注意力与 runtime | `ratio1_reuse_attention`、`ratio1_reuse_attention_runtime` | `ratio1_reuse_attention`、`make_ratio1_reuse_selection`、`ratio1_reuse_attention_step` | `ratio1_runtime_chain`（layer.20→24→25，1 步） | — |
| ratio-1 Full Attention 子层 | `ratio1_attention_sublayer` | `ratio1_attention_sublayer_step` | `ratio1_full_block`（layer.20，1 步） | — |
| ratio-1 Full Block | `ratio1_block` | `ratio1_block_step` | `ratio1_full_block`（layer.20，1 步） | — |
| ratio-1 Reuse Attention 子层 | `ratio1_reuse_attention_sublayer` | `ratio1_reuse_attention_sublayer_step` | `ratio1_reuse_block`（layer.20→23，默认 1 步） | 真实对照只在 Release 构建 |
| ratio-1 Reuse Block | `ratio1_reuse_block` | `ratio1_reuse_block_step` | `ratio1_reuse_block`（layer.20→23，默认 1 步） | 真实对照只在 Release 构建；FFN norm 与材料在私有夹具中被动态激活量化吸收、不可数值分离，只由真实对照与 FFN 参照覆盖 |

适用于全部行的限制：

- **环境与平台**：结论限 [BUILD §1](BUILD.md#1-支持环境) ENV-A 上的 CPU scalar。C++ 入口在八模式 MXCSR 下保持调用方完整 MXCSR（代表模式，非全部输入交叉）；Python 参照只保证结果不依赖舍入与 FTZ/DAZ，不承诺完整 MXCSR。未验证 SIMD/CUDA、官方 GPU 逐位等价与性能。
- **小尺寸 parity**：C++ 对 `ref/` 的逐位对照在缩小维度（典型 D/R/O=32、L/I=64 或 96、FFN 中间维 32 与九专家）、代表位置与代表历史长度上进行；完整模型形状的公共入口只以零或共享权重做消费 smoke，不是完整权重 parity。SWA 满窗、top-k 512、2048 块与候选池上限等边界由合成或虚拟历史覆盖。
- **真实权重样本**：`model_runner` 从真实 token 3 的空状态产生全主干真实激活，首步完整 logits 对照通过；随后两步验证连续贪心运行。其余层组 spec 使用人工有限 BF16 残差与显式 pre，连续层链见覆盖矩阵。历史至多 5 步，ratio-1 候选池为单块且全选，均未跨上述截断边界；所测样本未出现自然 Inf/NaN 极值。完整专家表绑定不等于全部专家求值。
- **失败与检出**：非有限中间值、晚失败与认证预算耗尽多为注入，只证失败保护，不证明自然全链可达；错误接线变体可能只改变接缝或状态载荷，残差差异可被 BF16 舍入吸收。调用方提供的历史、共享材料与状态不做来源认证。

量化路径与端到端：W4A16 decode 默认规划不变。K-E1 实现 parity 与相对官方 FP8 dynamic 路径的质量偏差分别验收；后者须从共同的量化前激活覆盖动态量化链并记录环境，不能以路径差异本身代替质量测量。K-E2 整数改写须相对官方路径独立验证。双 arch 顶层锁按冻结 prompt 集独立验收 sm80/sm120 端到端贪心逐 token 一致，不由局部参照保证。§2.9 三项 **[R]** 特性无参考实现，只能靠质量门禁三件套（困惑度 / needle / 贪心 parity）与官方 API 输出对照验证。Engram 三表（token_map/multipliers/primes）与官方逐位一致是 §2.6 不变量的硬要求。

尚未覆盖：

- **完整模型验证**：真实多步 logits 数值对照、随机采样与官方实现端到端一致；CPU 全主干真实首步及小尺寸多步覆盖见上表。
- **状态与 prefill**：会话持久化/恢复、batch、编码器-only prefill 与 SWA Bounded Replay；模型 session 自持完整层序的连续单 token 状态。
- **其他路径**：DSpark、视觉塔与 `bias_vl` 的真实路径、离线 pack 转换。
- **加速与目标机**：SIMD/CUDA kernel、K-E1/K-E2、官方 GPU 设备仲裁，以及 [HARDWARE](HARDWARE.md) 目标机上的运行与性能。

## 5. 采样建议（官方）

temperature 1.0，top_p 0.95 或 1.0，max_tokens ≥ 256K。[卡] chat_template.jinja（15KB）在 repo 根目录 [代码]。

## 6. 官方推理栈（已收编：`third_party/reference/`）

repo 自带最小推理栈 `inference/`（torch≥2.10、tilelang==0.1.8；无 HF transformers 建模文件）；其中 `engram.py` 为 Engram 编码/哈希官方实现（§2.6）。`encoding/` 为**聊天编码**官方实现（chat 模板、DSML 工具调用、思维链与 reasoning effort、图像占位；含 5 组输入/期望输出测试）。来源、commit 与维护规则见 `third_party/reference/PROVENANCE.md`（只读镜像，分析结论写入 docs/ 不写回）。

P0086 的 `tools/text_codec.py` 自持纯文本 DSML 编解码，以 `encoding/encoding.py` 和冻结例为格式参照：工具 schema 写入 system，调用使用带前导空格的 ` calls` / ` invoke` / ` parameter` 标签，tool 结果合并进 user；工具定义存在时保留历史推理。完整 completion 解析输出正文、推理与 OpenAI 函数调用。固定对照见 `tests/tools/test_text_codec.py`，调用与输入边界见 [BUILD §7.5](BUILD.md#75-按领域)。[代码]

