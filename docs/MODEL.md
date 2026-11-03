# MODEL.md — DeepSeek-V4.1-Flash 模型事实

**本页是模型事实的单一引用源。** 其他文档、代码注释、AGENTS.md 引用模型数字时一律指向本页，不得另立数字。

**来源标记**：
- **[卡]** HF 模型卡 · **[cfg]** 官方 `config.json` · **[代码]** 官方 `inference/` 参考实现（repo commit `93cb8a5`，本地镜像 `third_party/reference/`，见其 PROVENANCE.md）· **[报告]** 官方技术报告 arXiv:2609.19969 · **[ckpt]** 官方 checkpoint 实测：HF 快照 `2cba9e42`（48 shard），经 `tools/ckpt_inventory.py` 解析全部 shard 头部并扫描全部张量的原始编码（方法与命令见 [BUILD §7](BUILD.md#7-测试清单)，证据见 [P0016](../plan/p0016-checkpoint-inventory.md)）· **[算]** 推导算术（附式可复核）· **[待]** 待确认（附途径）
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

**全量编码扫描** [ckpt]：E4M3 与 E8M0 中没有 NaN 编码，BF16 与 FP32 中没有 NaN/Inf。E8M0 scale 编码范围 109–128（2^−18～2^1），其中路由专家 scale 为 115–128。路由专家的 E2M1 码点 8（负零）共 32,765,814,399 个，占全部 FP4 值的 5.88%，与码点 0（32,766,317,383 个）数量相当，因此 [QUANT §2](QUANT.md#2-位模式与零符号) 所述 `ref/` 与官方 FP4_TABLE 的零符号差异在真实权重中普遍出现。DSpark 层的 `gate.bias`/`bias_vl` 全为 +0。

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
| 参考实现注记 | 官方专家路径把 FP4 经 FP32 转为 FP8 参与 GEMM，再对累加值应用 scale；KV 的 inplace 量化回写输入 dtype，不可总括为所有 FP4 路径先反量化到 BF16。索引 QK 与专家 GEMM 的整数格改写须另行验证运算顺序、舍入与 parity，格式解码精确不单独证明计算等价 | [代码] kernel.py:167–172、538–553；详见 [QUANT §5](QUANT.md#5-验证链边界) |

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

**⑤ 状态**：压缩 id 缓存 `[B, max_seq_len]` int64 跨 prefill/decode 维护——**会话缓存设计的一个状态项**。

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
| K-Q1 | E2M1 ⇄ int8 整数格（LUT、nibble 打包/展开，沿 K 每字节 2 值） | `ref/`（与官方 convert.py 逐位一致，E2M1 码点 8 除外：本仓解码为负零，官方 FP4_TABLE 为正零，见 [QUANT §2](QUANT.md#2-位模式与零符号)） |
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

[代码] `inference/config.json:14–19` 固定主干专家数、激活数、打分函数及路由缩放；`model.py:67,811` 的 gate 温度默认 1.0，发布配置未覆盖；`model.py:824–825` 启用被选专家内归一化。`F.softplus` 默认 beta=1、threshold=20，严格在 `input*beta>threshold` 时返回线性值（[PyTorch 算子说明](https://docs.pytorch.org/docs/2.13/generated/torch.nn.functional.softplus.html)），否则为 `ln(1+exp(beta*x))/beta`；说明不规定 FP32 算法或设备逐位行为。gate 权重为 BF16、两种选择 bias 为 FP32（[ckpt]，P0016 的头部清单与 `tools/ckpt_inventory.py`）。CPU 分阶段舍入、确定性选择和失败契约见 [ROUTER](ROUTER.md)，选择理由见 [D0018](../plan/decisions/d0018-router-reference.md)。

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

各箭头表示参照与验收依赖，不表示源码推导即取得逐位等价或端到端证据；实现与验收状态以 `plan/STATUS.md` 和对应 P 条目为准。

```
官方参考实现 `third_party/reference/inference/`（布局与运算阶段来源）
  ├─ 格式与逐元素反量化：规格定义 + ref/formats.py、ref/dequant.py
  │    └─ src/quant/ C++ scalar codec 与给定 scale dequant
  │         └─ 同契约格式/逐元素 dequant kernel parity
  └─ 计算：官方源码阶段约束 + 独立精确算术 + 明确的 CPU 数值契约
       ├─ BF16 动态激活量化 CPU 规范：ACTQUANT → Python 量化参照
       │    └─ src/quant/ C++ scalar 激活量化 → 同契约激活量化 kernel parity
       ├─ 官方 FP8×FP4 阶段约束下的 CPU 规范：COMPUTE → Python 计算参照
       │    └─ src/quant/ C++ scalar 专家分组点积 → 同契约计算 kernel parity
       ├─ 官方 FP8×FP8 阶段约束下的 CPU 规范：COMPUTE §8 → Python 单输出点积参照
       │    └─ src/quant/ C++ scalar FP8 块缩放单输出点积 → 同契约计算 kernel parity
       ├─ mHC/RMSNorm CPU 规范：MHC → Python 基础参照与受控子层接线
       ├─ K-E1 W4A16：BF16 激活、权重反量化落点及累加规则一致的计算参照
       └─ K-E2 W4A8-int8：整数改写计算参照与相对官方路径的独立验证
```

格式与逐元素反量化契约见 [QUANT](QUANT.md)；BF16 动态激活量化 CPU 规范见 [ACTQUANT](ACTQUANT.md)，选择理由见 [D0010](../plan/decisions/d0010-act-quant-reference.md)，其输出可直接供给计算参照。官方 FP8×FP4 阶段约束下的 CPU 规范见 [COMPUTE](COMPUTE.md)，选择理由见 [D0008](../plan/decisions/d0008-expert-grouped-dot-reference.md)；FP8×FP8 的独立单输出契约见 [COMPUTE §8](COMPUTE.md#8-fp8-块缩放单输出点积)，选择理由见 [D0021](../plan/decisions/d0021-fp8-grouped-dot-reference.md)。每段快代码只对照上一级已验证的同契约 scalar；格式正确不证明归约、移动 scale、提前 BF16 或整数改写等价。官方 GPU 的归约、融合及 cast/FTZ 须设备仲裁，不能由 CPU 契约推定。

**验证链覆盖矩阵**（契约与上一级路由的唯一边界来源；各契约页只链接本表，验收状态仍以对应 P 条目为准）：

| 入口 | 契约 | 是谁的上一级 | 不能据此验收 |
| --- | --- | --- | --- |
| `ref/formats.py` | [QUANT §2～§3](QUANT.md#2-位模式与零符号) | 生产 codec | 有损编码、scale 生成 |
| `ref/dequant.py` | [QUANT §4](QUANT.md#4-反量化-api-与布局) | 生产给定 scale 反量化 | GEMM/GEMV、累加后乘 scale、移动或折叠 scale、提前 BF16、整数点积、动态量化 |
| `df_quant` codec | [QUANT §6](QUANT.md#6-生产-c-codecsrcquant) | 同契约格式 kernel；覆盖 K-Q1 与 K-Q3 的 E4M3FN/BF16 解码和 FP32→BF16 | 乘 scale（由下一行验收）、BF16→E4M3 编码、点积 scale 折叠 |
| `df_quant` 反量化 | [QUANT §7](QUANT.md#7-给定-scale-的生产-scalar-反量化) | 逐元素 dequant 类 kernel | 同 `ref/dequant.py` 行；不笼统表示 K-Q1～K-Q3 全部完成 |
| `ref/compute.py` | [COMPUTE §1～§4](COMPUTE.md#1-来源与参照边界) | 生产专家分组点积 | 逐元素 dequant 的后继、K-E1 W4A16、K-E2 整数改写、scale 生成 |
| `ref/fp8_compute.py` | [COMPUTE §8](COMPUTE.md#8-fp8-块缩放单输出点积)，独立 FP8×FP8 单输出 CPU 规范；证据归 [P0027](../plan/p0027-fp8-grouped-dot-oracle.md) | 同契约生产 FP8 块缩放单输出 scalar | FP8×FP4 计算或逐元素 dequant 的后继、完整 FP8 线性层/共享专家/完整 MoE、矩阵 API、scale 生成、真实 checkpoint 消费及生产加载器；测试侧二维选行与量化组合不替代上述验收 |
| `ref/fp8_linear.py` | [COMPUTE §9](COMPUTE.md#9-单-token-fp8-矩阵投影) 的单 token BF16 输入/输出、FP8 权重矩阵投影；证据归 [P0038](../plan/p0038-attention-projection-closure.md) | 同契约 FP8 单矩阵生产 scalar；组合参照的矩阵组件 | 生产矩阵、attention 组合、真实权重、模型激活、加载器及 batch；合成布局验证不代替完整模型投影 |
| `ref/attention_projection.py` | [ATTENTION_PROJECTION §1～§3](ATTENTION_PROJECTION.md#1-输入与输出)；实际矩阵/RMSNorm 组合、独立边界期望，证据归 [P0038](../plan/p0038-attention-projection-closure.md) | 同契约单 token RoPE 前完整 Q/共享 KV 生产 scalar | 生产组合、真实权重/激活、RoPE、KV cache、Compressor/Indexer、跨层复用、打分/输出投影、mHC/attn_norm 接线、完整 block/模型、batch、加载器与质量；小尺寸数值及受控全形状探针不代替完整真实 Q 验收 |
| `ref/bf16_grouped_linear.py` | [ATTENTION_PROJECTION §7～§8.1](ATTENTION_PROJECTION.md#71-独立分组收缩)；有限 BF16 因子、逐项 FP32 归约及末端 BF16，独立期望与证据归 [P0039](../plan/p0039-attention-output-projection-closure.md) | 同契约 BF16 分组生产 scalar；输出投影组合的分组组件 | 生产入口、checkpoint 反量化/绑定、真实权重与模型激活、通用 GEMM/batch；分组数值验收不代替完整输出投影接线 |
| `ref/attention_output_projection.py` | [ATTENTION_PROJECTION §6～§8.1](ATTENTION_PROJECTION.md#6-输出投影输入分组与输出)；实际 BF16 分组结果进入 FP8 矩阵，联合预检及边界观测，证据与验收归 P0039 | 同契约单 token 完整输出投影生产 scalar | 生产组合、真实权重/激活、逆 RoPE、打分/cache、完整 attention/block/模型、batch 与加载器；受控完整形状探针不代替真实完整权重求值 |
| `ref/rope.py` | [ROPE](ROPE.md)；固定双配置频率、Q/共享 KV 正向及 attention 输出逆向，独立有理区间与完整布局期望；证据及审议归 [P0040](../plan/p0040-rope-closure.md) | 同契约 RoPE 生产 scalar 的参照 | C++ 生产、GPU parity、KV 量化/cache、打分及完整 attention/block；人工 BF16 输入不是真实模型激活，位置样本不构成全位置穷举或性能证据 |
| `ref/sparse_attention.py` | [SPARSE_ATTENTION §1～§3](SPARSE_ATTENTION.md#1-输入边界与索引)；单 query 给定索引、共享 BF16 KV 的分块注意力与 sink，固定常量/指数独立认证、逐阶段原始位与完整布局期望；证据及审议归 [P0041](../plan/p0041-sparse-attention-closure.md) | 同契约无状态稀疏注意力生产 scalar 的参照 | C++ 生产、真实 sink 权重绑定、量化生成/内联解码、cache/索引生成、前后投影与 RoPE 组合、完整 K-A2/attention/block、GPU 等价及性能；人工 Q/KV 不是真实模型激活 |
| `ref/swa_attention.py` | [SWA_ATTENTION §1～§4](SWA_ATTENTION.md#1-输入与结果)；纯 SWA 单步实际组件组合、当前 KV 回写及保序窗口消费，独立边界期望、联合快照与失败传播；证据及审议归 [P0042](../plan/p0042-swa-attention-closure.md) | 同契约纯 SWA 单步生产 scalar 的参照 | C++ 生产、真实权重/激活、长期缓存、压缩与索引、mHC/attn_norm 包装、完整 attention 子层/block/模型、GPU 等价与性能；小尺寸真实数值和受控完整形状接线不代替完整权重求值，边界注入不证明全链可达 |
| `ref/swa_sublayer.py` | [SWA_SUBLAYER §1～§3](SWA_SUBLAYER.md#1-输入与结果)；mHC/RMSNorm 与纯 SWA 实际子层组合、显式上游 pre 与残差接线、三个正式结果、联合快照及失败传播；证据与审议归 [P0043](../plan/p0043-swa-attention-sublayer-closure.md) | 同契约单 token 纯 SWA Attention 子层生产 scalar 的参照 | C++ 生产、固定层真实权重子层组合、真实模型激活/缓存轨迹、长期缓存、压缩与索引、完整 block/模型、GPU 等价与性能；小尺寸真实链、受控完整形状接线及边界注入不替代完整权重求值或全链可达证据 |
| `ref/compressor.py` | [COMPRESSOR §1～§3](COMPRESSOR.md)；ratio-2 单 token FP32 投影/逐通道池化、BF16→RMSNorm 接缝与显式 pending 状态，独立期望及完成错误求值检出；证据与审议归 [P0049](../plan/p0049-compressor-closure.md) | 同契约 Compressor 生产 scalar 的参照 | C++ 生产、layer.2 真实权重/模型激活、RoPE/FP4/cache/Indexer、完整 K-A3/CSA2/整层及 GPU 等价。真实数值链仅小尺寸及代表边界，公开完整形状仅 p=0 零载荷实际投影，不代替真实完整权重；状态来源/跨调用参数一致性不认证；快照变异仅偶相位及代表载荷，不逐载荷充分证明。部分错误仅接缝可区分，非全部改变最终 latent。Python 环境为代表模式、控制位/已有 sticky 与 Decimal 隔离，不承诺完整 MXCSR；工作树不替代正式干净证据或人工审议 |
| `ref/compressed_attention.py` | [COMPRESSED_ATTENTION §1～§3](COMPRESSED_ATTENTION.md)；显式 SWA/双路压缩历史上的单 token Full 主体，同次 qr 共享、YaRN 局部回写、真实检索与命中主行解码、保槽序紧凑映射及完整输出投影；独立接缝期望与证据及已通过的参照人工审议归 [P0052](../plan/p0052-compressed-attention-closure.md) | 同契约压缩注意力生产 scalar 的参照 | C++ 生产、layer.2 真实权重/模型激活、Compressor 状态事务、持久缓存/会话、候选池/Reindex/Reuse、mHC/FFN/完整层或模型、GPU 等价及性能。真实数值为 D/R/A/L/G/O/H/I=32/32/2/64/2/32/2/64 的代表输入、所测位置及固定 W/K 的合成 N=513 截断/消费；完整模型形状仅受控接线，非完整权重数值证据。压缩漏接/错选/常量主行实际错误求值改变 hidden，其他适用变体可仅改变接缝；同次 qr 用调用计数及对象身份另证，非有限/认证耗尽是阶段注入，不证明自然全链可达。Python 环境只证控制位、已有 sticky 与 Decimal 隔离，不承诺完整 MXCSR；有效窗汇总非最终源码单窗全过，工作树不替代 formal_clean 或人工审议 |
| `ref/reuse_compressed_attention.py` | [REUSE_COMPRESSED_ATTENTION §1～§3](REUSE_COMPRESSED_ATTENTION.md)；显式共享主 KV/正式裸槽、本层 YaRN Q/SWA 与输出投影、独立期望及新增验证；ENV-A 参照阶段证据及已通过的人工审议，见 [P0054](../plan/p0054-reuse-compressed-attention-closure.md) | 同契约 Reuse 生产 scalar 的参照 | 数值限 D/R/A/L/G/O=32/32/1/64/1/32、代表短链、合成 p126～129 与 N513；公开完整形状仅 wrapper 路由。错槽、漏压缩、混源层局部窗口及常量主行完成错误求值改变 hidden；部分负例使用专用合成历史/零 Q，不称同参数自然模型轨迹。旋转/局部回写及偏移额外变体仅接缝差异，非全部改变 hidden；失败/耗尽含注入，不证明自然可达。Python 环境为代表控制位、已有 sticky 与 Decimal 隔离，非完整 MXCSR。有效证据跨稳定窗、测试辅助修复与定向补证保留，非最终源码单窗全过；不验收 C++、真实权重/激活、来源认证、会话/Reindex、完整层/模型、GPU 或性能 |
| `ref/compressed_attention_publish.py` | [COMPRESSED_ATTENTION_RUNTIME §6](COMPRESSED_ATTENTION_RUNTIME.md#6-full-正式选择发布)；新增编排直接组合既有组件正式结果，同次发布位置/可见行数/selected 与下一状态，两种入口共核心；新增独立期望、证据及已通过的参照人工审议归 P0054，旧 oracle 未改 | 同契约 Full 正式发布生产出口的参照 | 数值限 D/R/A/L/G/O/H/I=32/32/1/64/1/32/1/64；规范空状态连续 p0..3、代表合成 p3，Full→Reuse 实际交接为连续 p0/1 及代表 p3，两层输入为人工独立序列，不是完整 Block 层间激活。旧 Full/runtime/trace 禁用及新投影/选择调度调用计数证接线，非内部每项算术计数；失败不发布为下游注入传播，不证明自然可达或跨调用事务。公开完整形状仅 wrapper 路由，未证满窗/大历史新发布或真实权重；其余环境/稳定窗及未验收边界同上行 |
| `df::attn::reuse_compressed_attention` | [REUSE_COMPRESSED_ATTENTION §4](REUSE_COMPRESSED_ATTENTION.md#4-c-接口工作区与交付)，直接上一级为已审 Reuse 参照；显式只读选择/主行、本层 Q/SWA/输出、联合预检与成功后双结果交付。ENV-A 三配置新增消费/合同/环境、共享上级对照、源码变体及已审生产证据归 P0054；同一受测提交另完成独立干净三配置新增增量，最终人工关口保留 | 同契约 Reuse 快路径 | 公共完整模型为 zero/shared 权重 p0→1 调用 smoke，逐元素零幅值结果及本层正式 KV 续接，不是完整权重独立数值 parity。上级对照限 D/R/A/L/G/O=32/32/1/64/1/32、p0..3、合成窗口 p126～129 和 N513；人工共享材料不认证来源。存储/PROT_NONE、计数地址元数据、new 族及小栈为代表探针，未全面拦截 malloc。完整 MXCSR 为普通/trace 成功、外部拒绝、运行失败/耗尽的代表八模式；失败/耗尽含构造材料及私有预算缩减，不证明所有自然轨迹。三类源码变体分别改变正式 selected、hidden、current KV，只有错槽类据此证明 hidden 检出；未声称全部错误改变 hidden。历史工作树证据跨窗；独立干净受测提交的新增 scalar/合同另为单窗通过，不重跑已审参照或源码变体。部分直连负控/临时 raw 未完整持久化，reuse-bad-position 没有专属留存 invocation，不称所有负例逐三配置原始证据完备；checkpoint 另由下方集成行记证，不验收真实激活、会话/Reindex、完整层/模型、GPU 或性能 |
| `df::attn::compressed_attention_step_publish` | [COMPRESSED_ATTENTION_RUNTIME §6](COMPRESSED_ATTENTION_RUNTIME.md#6-full-正式选择发布)，直接上一级为已审发布参照；selected 与状态/hidden/current KV 同次统一提交，返回仅借用调用方正式缓冲的 p/N/裸槽描述符，私有 trace 仅 latent。ENV-A 已审生产证据及独立干净三配置新增增量归 P0054，最终人工关口保留 | 同契约 Full 正式发布快路径 | 公共完整模型仅 zero/shared 权重 p0→1 smoke；私有上级对照为 D/R/A/L/G/O/H/I=32/32/1/64/1/32/1/64、p0..3，同输入一次参照共享三配置普通/trace；连续交接由各执行器正式结果驱动，但逐步共享首执行器结果形成共同请求，不称各执行器独立轨迹。selected 空/非空完整范围及返回借用身份、失败保护和修复 retry 按代表类验证，不认证任意外部状态来源。最后非法位置探针只定向补证所在拒绝方法，其他有效结果继承；其余环境/工作树、资源和未验收边界同上行 |
| `tools/ckpt_reuse_compressed_attention.py` 与 `df_reuse_compressed_attention_ckpt_exec` | [REUSE_COMPRESSED_ATTENTION §5](REUSE_COMPRESSED_ATTENTION.md#5-layer2layer3-真实绑定与知识路由)；同快照 layer.2 Full／layer.3 Reuse 三十四张量、双 wo_a 全量独立核验，两条人工输入从各自空状态实际执行正式发布及消费，本层正式 KV 续接本层窗口；一次新公开组合参照共享三配置普通/trace。ENV-A 已审工作树及独立干净 formal_clean 真实六模式证据归 P0054 | Full→Reuse 共享交接的真实权重集成，不新增数值 oracle | 工作树非正式；独立干净受测提交 dirty=false、身份稳定，不替代最终人工验收。仅五步 p0..4、两个完成组和 pending 尾部，未满窗／top-k 截断；人工双序列非完整 Block 层间激活或模型轨迹，不认证共享来源、会话／Reindex、完整层／模型质量、GPU 或性能。历史合成二十一项有效证据跨三窗，父环境误传、p4 输入同值及 converted 漂移晚拒保留；修正后的受测提交另以单窗通过二十一项，converted 前置 guard 确认零参照调用拒绝，同请求缓存共享无重复主成功。合成主成功为私有形状 private_observe，formal 为完整形状 public_trace，不混同；两次真实运行分别独立求一份新参照，旧报告非数值真值。原始进程字节、源码／模块／载荷／转换／序列／构建及运行产物身份核对；绑定／故障主要首执行器，不宣称每负例三配置或全部进程留存，不外推全部故障或任意二进制构建来源 |
| `ref/compressed_attention_runtime.py` | [COMPRESSED_ATTENTION_RUNTIME §1～§3](COMPRESSED_ATTENTION_RUNTIME.md)；单序列 ratio-2 Full 逐 token 编排、显式 pending/双路历史/SWA 窗口、完成组当步可见与成功后交付下一状态；独立组件期望与 ENV-A 新增验证证据及已通过的参照人工审议归 [P0053](../plan/p0053-compressed-attention-runtime-closure.md) | 同契约跨步编排生产 scalar 的参照 | C++ 由下一行单独记证；layer.2 新入口及 formal_clean 真实权重由下方集成行单独记证。真实数值限 D/R/A/L/G/O/H/I=32/32/1/64/1/32/1/64；从空状态连续 p=0..9，窗口为合成 p126～129 及 p126 起三步，top-k 为合成 N511/512/513，非全位置/全输入。完整模型仅公开 wrapper 路由，非完整形状编排或完整权重数值。错误历史/规则对照非实际源码变体，同集合换序可仅改变下一状态，部分伪造历史消费切换参数，不称同参数自然轨迹；Inf latent、下游失败和耗尽为注入传播，不证明自然可达。Python 环境只证代表控制位、已有 sticky 与 Decimal 隔离，不承诺完整 MXCSR。34 项有效证据跨两稳定窗，首窗测试辅助失败及五项定向补证保留，未改参照；工作树不替代人工审议、正式干净证据、持久缓存/会话、完整层/模型、GPU 或性能 |
| `df::attn::compressed_attention_step` | [COMPRESSED_ATTENTION_RUNTIME §4](COMPRESSED_ATTENTION_RUNTIME.md#4-c-接口容量与存储)，直接上一级为 `ref/compressed_attention_runtime.py`；调用方显式状态、跨组件联合预检、分段历史读取及单步统一提交，普通/trace 共核心；ENV-A 工作树三配置新增六入口、20 项共享对照、三类实际源码变体及受影响四组件直接回归，证据及生产审议归 P0053 | 同契约跨步编排快路径 | 本项新入口及 formal_clean 真实权重由下方集成行单独记证；公开完整形状为共享零权重空状态 p0→1 两步实际消费，非完整权重数值。上级数值对照限 D/R/A/G/O/H=32/32/1/1/32/1、L/I=64/64与96/96，短连续链、代表位置及合成 N511/512/513；多执行器使用同输入精确比较，连续状态由首执行器返回值驱动共同请求，非各执行器独立轨迹。范围/别名/PROT_NONE、分配及小栈为代表类；只用合法元数据探针验证地址/计数溢出，不构造越界 span。MXCSR 为代表八模式普通/trace 成功、外部拒绝、运行失败与缩减预算耗尽；低预算仅私有映射到既有 Compressor 耗尽入口，不改生产预算。三类源码变体实际改变进度/pending/窗口，不宣称改变 hidden 或覆盖所有故障；真实新行当步消费由普通对照另证。有效证据跨稳定窗，初始编译/偶步误拒及定向修复保留，不称最终源码单窗全过；命令窗保留顶层原始日志，scalar 驱动的 C++ 子进程字节未逐次独立封存，源码变体报告另留其原始响应。其余持久缓存/完整层/模型/GPU/性能边界同参照行 |
| `tools/ckpt_compressed_attention_runtime.py` 与 `df_compressed_attention_runtime_ckpt_exec` | [COMPRESSED_ATTENTION_RUNTIME §5](COMPRESSED_ATTENTION_RUNTIME.md#5-layer2-绑定与知识路由)；沿既有 layer.2 二十一张量绑定与 wo_a 转换核验，新参照及生产入口从规范空状态实际步进，上一正式状态直接进入下步，逐步比较完整有效 pending/双路压缩前缀/SWA、两正式输出及最小 latent/selected 接缝。ENV-A 十七项合成、工作树及独立干净三配置 formal_clean 真实六模式证据归 P0053 | 单序列 Full 跨步入口的真实权重集成，不新增数值 oracle | 工作树证据非正式；独立干净正式窗 dirty=false、身份稳定，不代替最终人工审议；实际仅五步 p0..4、两个完成组与 pending 尾部，未跨满窗或 top-k 截断。人工 BF16 激活不是真实模型轨迹、完整层/模型质量或性能证明。绑定及故障探针主要首执行器，共享成功链覆盖三配置普通/trace；直接状态对象身份与调用计数证参照复用。formal dirty 门禁为直接 helper 与参数探针，未运行私有形状伪正式证据。协议篡改只证 harness，源码/工件身份不认证任意外部二进制构建来源；超时原始字节归档仅静态审阅，未主动诱发超时。有效合成跨稳定窗，首轮执行器哨兵误报及定向补证保留，不称最终源码单窗全过；真实单窗源码/模块/载荷/输入/转换/执行器身份稳定、原始进程字节封存；独立干净新增增量为同一受测提交的单窗验证，不重跑已审独立参照或源码变体。其余持久化/会话、其他模式、完整层、GPU 与性能边界同参照行 |
| `df::attn::compressed_attention` | [COMPRESSED_ATTENTION §4](COMPRESSED_ATTENTION.md#4-c-接口容量与整体交付)，直接上一级为 `ref/compressed_attention.py`；单 token Full 主体、正式 qr 私有接缝、YaRN、紧凑主行消费及双结果统一提交；ENV-A 工作树及独立干净三配置新增六入口、20 项共享参照对照，以及已审六类实际源码变体与受影响投影/RoPE 直接回归，证据及人工关口归 P0052 | 同契约压缩注意力快路径 | 独立干净证据不替代最终人工验收；layer.2 真实权重由下一行单独记证。公开完整形状仅零/共享权重的非空实际消费；上级数值对照限 D/R/A/G/O/H=32/32/2/2/32/2、L/I=64/64与96/96、代表位置及合成 N511/512/513，非全域。外部拒绝/存储关系与 PROT_NONE 为代表类；new/new[] 含对齐探针不拦截全部 malloc，代表小栈不证明静态上界。完整 MXCSR 普通/trace 成功、外部拒绝、运行数值失败和预算缩减耗尽为代表矩阵。qr 误接在 N513 实际改变所选槽；部分变体只改变接缝，固定错误主行实际改变 hidden，原两行置换未改 hidden 不计该项检出。有效阶段跨窗保留，不称最终单窗全过；缓存/会话、真实模型激活、完整层、GPU 与性能边界同参照行 |
| `tools/ckpt_compressed_attention.py` 与 `df_compressed_attention_ckpt_exec` | [COMPRESSED_ATTENTION §5](COMPRESSED_ATTENTION.md#5-layer2-真实绑定与知识路由)；layer.2 同快照二十一张量、wo_a 一次转换及独立全量核验，Python/C++ 从空状态实际逐步传递状态、latent、双路行与本步快照，返回 current 续接局部窗口；一次新参照供三配置普通/trace，共核对上游产物、十二接缝及两正式结果。ENV-A 十五项合成、工作树及独立干净 formal_clean 真实六模式证据归 P0052 | layer.2 上游至 Full 压缩注意力主体的真实权重集成入口，不新增数值 oracle | 工作树证据非正式；独立干净正式窗 dirty=false、身份稳定，不替代最终人工验收。仅五步 p=0..4、两个完成组与 pending 尾部；未跨满窗，不足 top-k 全选，不能替代合成大历史截断或全位置覆盖。所测 hidden/current 均非零有限，未证明最终 Inf/NaN/正负零全链样本。人工 BF16 不是真实模型激活/模型轨迹；不证明历史来源、跨步事务、持久缓存、完整层/模型、GPU 或性能。绑定/拒绝主要首执行器，计数用例及真实六模式覆盖三配置，非每负例三路；顶层 oracle_steps 单次有透明计数，内部组件次数是编排记录。响应篡改只证协议/比较器，非算术变体；源码/载荷/运行工件身份不认证任意外部二进制构建来源或全部后代超时回收。工作树有效证据跨窗，失败与定向补证保留；独立干净新增增量为同一受测提交的单窗验证，不重跑已审独立参照或源码变体 |
| `tools/ckpt_ratio1_kv.py` 与 `df_ratio1_kv_ckpt_exec` | [RATIO1_KV §5](RATIO1_KV.md#5-layer20-真实绑定与知识路由)；同快照 layer.20 四 BF16 张量按名有界绑定、同次 latent 双路正式编码与既有重建，各位置实际调用公开/同核心入口；一次新公开参照共享三配置普通/trace。ENV-A 25项新增合成、完整模型五步工作树真实组合，以及受测提交 `9024828` 的独立干净25项合成与 formal_clean 真实六模式证据归 [P0057](../plan/p0057-ratio1-kv-closure.md) | ratio-1 双路行生产的真实权重集成，不新增数值 oracle | 真实仅人工 BF16 p0..4、完整D/L/I，51,000项正式编码/位置/接缝及本地既有重建比较；不是真实模型激活、主注意力或完整层轨迹。工具认证实际 safetensors 名称/header/绝对区间，执行器信任已认证区间并检查协议/边界/finite及实际求值，不独立重解析header。仅四个名字及其所在分片，未扫描无关分片；全model index总大小/无关条目不在此选择性责任内。新工具模块code与源直接等值、source-only依赖/关键callable/实际Binding及载荷/执行器在数值前后核验；工件身份不认证任意外部二进制构建来源。合成数值限32/96/64与32/128/96，绑定/负控以代表执行器为主，共享成功链覆盖全部三配置；静态截断属header/区间拒绝，不等于并发载荷短读。每次真实运行各求一份新参照，五次trace、零普通参照调用供六模式，不拼旧报告。历史工作树证据非正式且跨窗，独立干净新增合成另对固定受测提交单窗通过；正式真实窗dirty=false、formal_clean=true，内外身份稳定，不替代最终人工验收。ASan仅标记C++子进程；未验收真实激活、历史/cache/runtime、主注意力、完整层/模型、GPU 或性能 |
| `df::attn::ratio1_kv` | [RATIO1_KV §4](RATIO1_KV.md#4-c-接口存储与整体交付)，直接上一级为已审双路参照；同源 latent/因子、索引先主后、联合预检及四份正式编码/最小观测统一交付。ENV-A 三配置新增 C++ 消费/合同/环境/认证、26方法共享上级对照及三类实际源码变体；受测提交 `9024828` 另完成独立干净 Debug/Release/core ASan+UBSan 的12个原生入口与一次26方法共享对照，证据及人工关口归 [P0057](../plan/p0057-ratio1-kv-closure.md) | 同契约 ratio-1 双路行快路径 | 公共完整模型仅 zero/shared 权重 p0/1 的四次 public-header-only 结构 smoke；默认 Python public 方法只查协议路由，非完整权重独立 parity。上级数值限 D/L/I=32/96/64、32/128/96，代表 p0/1/2/7/8及C−1、零符号及构造索引 Inf；自然索引 Inf 材料不外推全部极值轨迹。容量/PROT_NONE/别名/地址计数为代表探针，工作区只保护有效前缀；new族不覆盖全部 malloc，私有256KiB栈非静态界。普通/trace 成功、外部拒绝、实际主路失败和私有缩预算耗尽保持完整 MXCSR 的八模式只用代表正常数，不等于 FTZ/DAZ/舍入/次正规全交叉；预算只控制 RoPE。三源码变体分别错共享位置、主路位置及量化输入，均改变正式 packed，部分同时改变 scale；跳旋转量化输入可仅改正式编码而 trace 旋转仍正确。完整依赖身份由外层全源码/二进制起止窗保证，驱动默认少量文件身份不等同闭包证明；ASan只预载标记C++子进程。工作树阶段跨窗，独立干净新增增量另对固定受测提交单窗通过，继承已审参照/变体而不重跑；layer.20 真实权重由集成行单独记证，不替代最终人工验收。未验收真实模型激活、缓存/runtime、主注意力、完整层/模型、GPU 或性能 |
| `df::attn::ratio1_attention` | [RATIO1_ATTENTION §4](RATIO1_ATTENTION.md#4-c-接口工作区与统一交付)，直接上一级为已审 `ref/ratio1_attention.py`；同源 qr、候选检索正式双出口与主行紧凑消费、联合预检及四类正式产物/最小观测成功后提交。ENV-A Debug/Release/core ASan+UBSan 新增原生验证、27方法共享上级对照与三类实际源码变体；受测提交 `3a42c62` 另完成源码外独立干净三配置12个原生结果及一次27方法共享对照，证据及人工关口归 [P0058](../plan/p0058-ratio1-attention-closure.md) | 同契约 ratio-1 Full 主注意力快路径 | 本行生产阶段的公共完整模型只证零/共享权重 p0/1 smoke，完整权重组合由下方 checkpoint 行单独记证；上级数值限 D/R/A/G/O/H=32/32/2/2/32/2、L/I64及96、代表 p0/1/2/7/8、窗口p126～129、N511/512/513及N521，人工历史不认证来源。容量/别名/PROT_NONE、new族及256KiB小栈均为代表类，不覆盖全部malloc或静态资源上界；普通/trace成功、外部拒绝、真实数值失败及缩预算耗尽的完整MXCSR为代表八模式，非全输入交叉。真实wo_a晚失败验证选择/候选/inverse及累加阶段已到达，四out/trace不变；共享只读重复例的首轮reset前未查尾部，仅第二轮有完整trace/尾部验证。qr与主行源码变体均改变hidden，qr另改selected；池发布变体只改blocks，产物故意违反池去重/升序，不称合法池间差异或大池截断证明。最终hidden Inf/NaN仅极值构造材料，不推定自然全链；Python驱动默认仅小形状数值，不提供完整模型数值。历史工作树有效证据跨稳定窗，辅助类型/断言/适配失败、ASan启动次序及定向补证保留，不追认为历史最终源码全套单窗通过；同受测提交的正式新增增量各单窗通过，继承已审参照/变体而不重跑，layer.20正式真实权重由下行单独记证。不替代最终人工验收、真实模型激活、状态/cache/runtime、Reindex/Reuse主体、完整层/模型、GPU或性能 |
| `tools/ckpt_ratio1_attention.py` 与 `df_ratio1_attention_ckpt_exec` | [RATIO1_ATTENTION §5](RATIO1_ATTENTION.md#5-layer20-真实绑定与知识路由)；同快照 layer.20 二十原始张量按名/形状/dtype/header/字节区间选择性绑定，wo_a 一次转换及完整独立核验；每步正式 ratio1_kv 双路行先追加，再由主注意力实际消费，正式 current_kv 续接局部窗口。ENV-A 工作树三配置构建、30方法有效合成与完整形状五步真实六模式；受测提交 `3a42c62` 另完成源码外独立干净30方法合成及 formal_clean 真实六模式，证据及人工关口归 [P0058](../plan/p0058-ratio1-attention-closure.md) | ratio-1 Full 主注意力的真实权重集成，不新增数值 oracle | 真实仅人工有限 BF16 p0..4、N1..5、池单块[0]且全选；所测 hidden/current 非零有限，未跨满窗/块/选择上限，不是真实模型激活、完整层轨迹或质量证明。一次上游普通行生产与一次 attention trace 每步各一，共享三配置普通/trace的1,721,184项比较；wo_a完整核验按band流式执行，不把一次核验混同一次底层dequant调用。合成限 D/R/A/G/O/H=32/32/2/2/32/2、L/I64及96、九步；绑定/负控主要代表执行器，共享成功六模式另用同一独立fixture期望复核。memory为直接helper正负控，formal consumed为置状态谓词控制，NaN控制只证fixture比较器；ASan首执行器转换选路为静态复核及条件断言，本次实际转换由Debug执行。工具认证safetensors名称/header/绝对区间，执行器只核协议/区间/内容/实际求值，不独立重解析header；工件身份不认证任意外部二进制构建来源。source-only模块/关键callable/Binding与converted内存/载荷/输入/执行器起止门禁保留。历史工作树有效合成跨窗56次方法执行，辅助失败、指纹误报及一次宽窗并发源码漂移保留；漂移宽窗不追认为稳定，通过项按独立子进程身份或未变测试源继承。历史真实窗dirty=true、formal_clean=false；同受测提交的正式30方法合成另于单窗通过，正式真实窗dirty=false、formal_clean=true，内外身份稳定，两次真实各求一份新参照，不拼旧报告。独立非数值审计核原始工件/身份/引用而不复算数值；注册解释器与完整环境另按原始JSON精确复核，首轮审计辅助路径误报及非数值补证保留，不改变受测源码或重跑数值。不替代最终人工验收；不验收状态/cache/runtime、Reindex/Reuse主体、完整层/模型、GPU或性能 |
| `tools/ckpt_reindex_attention.py` 与 `df_reindex_attention_ckpt_exec` | [REINDEX_ATTENTION §5](REINDEX_ATTENTION.md#5-layer20layer24-真实绑定与知识路由)；同快照 layer.20 二十张量与 layer.24 十六张量选择性绑定，两层 wo_a 各一次转换及完整独立核验；正式双路行追加→源 Full 正式池→消费层 Reindex 主体，两层仅以各自正式 current KV 续接 SWA。ENV-A 三配置增量构建、30方法有效合成及完整形状五步真实六模式；受测提交 `df8aa4f` 另完成源码外独立干净三配置30方法合成及 formal_clean 五步真实六模式，证据与人工关口归 [P0059](../plan/p0059-reindex-attention-closure.md) | ratio-1 Reindex 主注意力的双层真实权重集成，不新增数值 oracle | 真实仅两条独立人工有限 BF16 输入的 p0..4、N1..5，池单块[0]且全选，未跨满窗/块/选择上限，不替代已审大池裁剪/读域证明；不是连续跨层 hidden 前向、真实激活、完整层轨迹或质量证明。一次新组合每步实际调用上游普通行生产、源 Full trace及消费 Reindex trace各一，共享三配置普通/trace的3,431,658项载荷比较；两份wo_a各33,554,432元素的独立核验按band流式执行，不把band次数当转换次数。所测两层hidden有限非零、current互异仅为观测。合成限 D/R/A/G/O/H=32/32/2/2/32/2、L/I64及96、九步；绑定/故障主要代表执行器，主成功六模式另匹配独立fixture。metadata/type/callable漂移是明确子进程注入，NaN负控只证比较器；静态截断不等于并发短读。工具认证名称/header/绝对区间，执行器只验协议/区间/内容及实际求值，不独立重解析header；仅选中36名字及所在两分片，不扫描无关权重，身份不认证任意外部二进制构建来源。source-only/实际callable别名/材料type与codes/两转换载荷/输入/执行器门禁保留，ASan仅精确标记C++子进程，转换由Debug执行。有效合成跨三稳定窗共56次方法执行，10+14项继承原身份、末六项复用已核身份与fixture/input的原始正控而不重求主成功参照；post-oracle漂移及单执行器artifacts仍真跑，原始失败/辅助修补均保留，不称最终源码全套单窗通过。历史真实内外身份窗稳定、dirty=true、formal_clean=false；同受测提交另以独立干净单窗通过30方法，正式真实另求一份新参照，dirty=false、formal_clean=true、内外身份稳定，不重标历史有效窗。独立审计只核原始工件/指纹不复算数值；报告command省略-I，以实际启动旁证为准，消费转换canonical标签为源层helper键、actual/raw仍为layer.24。不替代最终人工验收；不验收runtime/Reuse、完整层/模型、GPU或性能 |
| `df::attn::reindex_attention` | [REINDEX_ATTENTION §4](REINDEX_ATTENTION.md#4-c-接口工作区与统一交付)，直接上一级为 `ref/reindex_attention.py`；显式池/共享双路前缀及本层 SWA、同次 qr 重检索与选中主行消费，hidden/current KV/全局选择成功后统一交付。ENV-A Debug/Release/core ASan+UBSan 原生验证、34方法共享上级对照、三类实际源码变体及私有提取影响的 Reindex 直接回归；受测提交 `df8aa4f` 另完成源码外独立干净三配置12个原生结果与一次34方法共享对照，证据与人工关口归 [P0059](../plan/p0059-reindex-attention-closure.md) | 同契约 ratio-1 Reindex 主注意力生产 scalar | 公共完整模型仅 zero/shared 权重 p0/1 的 public-header-only smoke，未测完整权重 wire 数值。常规上级数值限 D/R/A/G/O/H=32/32/2/2/32/2、L/I64及96，另有1主头/1索引头材料；代表 p0/1/2/7/8、窗口p126～129、N511/512/513/521。真正裁剪池 N16386 排除首块，池内16,378行实际执行上级 query/score，正式全局选择8..519；零Q/索引权重及1主头/1索引头不外推一般非零大池。N18425 非连续池/末块及四路池外 PROT_NONE、池内未选主 packed 不读、scale/index非法预拒绝由原生代表探针证明；人工历史不认证来源。容量/别名/尾部、new族与256KiB栈不是全malloc或静态资源上界，完整MXCSR为普通/trace成功、拒绝、晚失败和缩预算耗尽的代表八模式，非全输入交叉。真实wo_a晚失败核选择/候选/稀疏/inverse及累加阶段已到达，三out/trace不变；最终hidden Inf/NaN仅构造极值。qr变体改变selected；主行常量及小p7非单射偏移恢复变体改变hidden，后者保持正式选择，不是大池错映射变体。有效证据跨稳定窗：environment/certification继承旧二进制，旧native无同期源副本；初始无效探针/假绿与定向修补均保留。数值/变体保留原受测执行器身份，最终执行器仅补四方法，不称最终源码全套单窗通过；工件审计不重算数值。历史工作树dirty=true、formal_clean=false；固定受测提交的新增原生/34方法另于独立干净稳定窗全部通过，已审45方法参照、源码变体与旧直接回归仅核身份继承、不重跑。二进制哈希链从注册阶段开始，configure/build/flags空监视映射不称产物前后恒定；scalar raw未逐子进程封存时间及完整环境，以外层身份、标记及启动逻辑界定ASan范围。不替代最终人工验收；checkpoint由上方集成行单独记证，不验收真实激活、runtime/Reuse、完整层/模型、GPU或性能 |
| `tools/ckpt_ratio1_reuse_attention.py` 与 `df_ratio1_reuse_attention_ckpt_exec` | [RATIO1_REUSE_ATTENTION §5](RATIO1_REUSE_ATTENTION.md#5-layer20layer24layer25-真实绑定与知识路由)；同快照 layer.20/24/25 的49原始张量选择性绑定、三份 wo_a 各一次转换/完整独立核验；正式双路行→Full 正式池→Reindex 正式选择→只读适配→Reuse 精确共享主前缀，各层仅续接自身正式 current KV。ENV-A 历史三配置新增构建、29方法有效合成及五步真实组合/单模式恢复；受测提交 `5c97eb6` 另完成源码外独立干净三配置30方法合成与完整模型 formal_clean 五步真实六模式，证据及人工关口归 [P0060](../plan/p0060-ratio1-reuse-attention-closure.md) | ratio-1 Reuse 主注意力的三层真实权重集成，不新增数值 oracle | 真实限三条独立人工有限 BF16 输入 p0..4、N1..5、单块池及全选，非连续 hidden 前向、真实激活、完整层或质量证明；大历史/错误选择区分沿已审证据。三份 wo_a 各67,108,864字节完整核验，不把分带次数称转换次数。一次新五步参照共享模式，普通每模式86,310项、trace每模式1,621,334项载荷比较；原外层10800秒超时rc124，工具未写总报告/最终内层身份，不称原工具六模式PASS。原五模式rc0且stderr空、比较成功见原始进度/工件；迟接管末trace与已核Debug trace字节相同但原退出码未知。仅末ASan trace沿原输入/三转换载荷另执行一次，已知rc0、stderr空、字节同基线，恢复窗49区间/依赖起止稳定；继承已由新参照核过的Debug trace，不重算参照/转换或重跑前五模式，恢复PASS不替代原总报告或formal_clean。恢复比较器曾用read_text归一化换行，其字节相等另有独立依据；失败报告持久化与合法非有限hidden比较域限制保留。合成限私有小形状、L/I64及96与九步，29方法跨两窗30次执行：首窗28过/1删除绑定负例失败，仅加前置集合/类型检查后补失败方法；不称最终源码单窗全套通过。原生构建四枚举算术告警保留，显式转换后新增三配置无告警；已审核心/参照未改，旧证明不重跑。合成156+8份调用元数据含预期故障，不称所有调用成功；内嵌主成功报告的临时raw文件已清理，仅留响应/元数据和文件哈希。164份环境JSON原0644，已留原权限/哈希/时间后收紧0600，不追认历史私密权限；新增本地独占0600 writer，仅补第30项dummy子进程权限验证，原29方法体不变；其共享class setup仍执行三份小尺寸合成wo_a转换，未重算组合参照或运行引擎，不称零数值求值。该前台补证仅保留观察回执/源码身份，未另封原始流、完整环境及起止窗，不补造历史。以上历史窗dirty=true、formal_clean=false；固定受测提交另于干净检出单窗通过30方法，新正式真实窗口另求一次五步参照，三份wo_a各一次转换，三配置六模式9子进程均rc0且stderr空，共5,122,932项载荷比较，formal_clean=true、dirty=false、内外身份稳定，不重标历史超时窗。正式执行器/库/预载及781份源码身份按起止窗核对，环境工件0600；真实ASan仅定向LD_PRELOAD，ASAN/UBSAN选项未显式设置、沿运行库默认，9份stderr均空，不冒称该窗使用了原生/共享对照的显式严格选项；独立审计不重算数值，源码外detached worktree共享git对象库，不称完全独立clone。合成主正控raw仍以内嵌报告/哈希继承，不扩大原始文件保留范围；真实输入和短历史限制不变。不验收runtime、完整层/模型、GPU或性能 |
| `df::attn::ratio1_reuse_attention` 与 `make_ratio1_reuse_selection` | [RATIO1_REUSE_ATTENTION §4](RATIO1_REUSE_ATTENTION.md#4-c-接口工作区与统一交付)，直接上一级为已审 `ref/ratio1_reuse_attention.py`；独立 ratio-1 Reuse 公共入口与 Full/Reindex 只读正式选择适配，selected 域预检/消费、本层 hidden/current KV 及最小观测成功后统一交付。ENV-A Debug/Release/core ASan+UBSan 新增12个原生结果、24方法共享上级对照及三类实际生产源码变体；受测提交 `5c97eb6` 另完成源码外独立干净三配置12个原生结果与一次24方法共享对照，证据与生产人工关口归 [P0060](../plan/p0060-ratio1-reuse-attention-closure.md) | 同契约 ratio-1 Reuse 主注意力生产 scalar | 完整模型仅零参数 p0/1 的 public-header-only smoke；Full/Reindex 适配仅元数据/借用指针与 PROT_NONE 不读，非真实上游链或来源认证。上级数值限 D/R/A/G/O=32/32/2/2/32、L64，另单头/单组 L64/96；代表 p0/1/3/7/8、窗口p126～129、N511/512/513/521。原生 N521 保护未选前缀 packed/scale 页、选中非法 scale 预拒绝及非连续槽映射，不外推上下文上限或全部页；有限域/别名/尾部/地址计数与 new族、小栈均为代表探针，不覆盖所有malloc或静态资源界。普通/trace 成功、拒绝、实际晚失败和缩预算耗尽的完整 MXCSR 为代表八模式，非全部输入交叉；真实 wo_a 极值晚失败验证 inverse及累加到达，正式结果/观测不变。wire运行失败仅投影生成非有限，不冒称晚失败。主槽/局部源错误变体改变hidden，正式回写变体只改current KV；均为p7零Q强输出人工材料，局部源初次只改单行未改hidden不计检出，后续仅补全部局部行替换并借用已核相同请求/正确原始基线，不重算参照。该补证未同期捕获scratch执行脚本/继承raw及复用object/库的起止哈希，现存字节核对不追认为严格窗内不变；子进程环境仅外层继承，不作完整工件窗认证；补证重复字段解析及工具依赖身份未统一fail-closed为已披露限制，实际raw另经独立严格解析。未新增最终hidden Inf/NaN完整数值证明。初构建两类共六告警与CTest非法正则假空注册保留，后者非有效注册；修正注册8/8/7含sanitizer排除独立参照，告警仅删未用测试函数/形参名后增量重建无告警。原生/24方法保留原二进制身份，最终重建不冒充数值复跑，非最终源码单窗全套通过。共享对照63原始调用含7个预期harness故障辅助，56个真实执行器调用均正常且stderr空，不能称所有子进程成功。逐调用环境/时间/源码及二进制起止字节保留，外层稳定窗补充完整源码身份；旧私有核心、oracle与已审参照未改，旧证明不重跑。历史生产窗dirty=true、formal_clean=false；固定受测提交的独立干净新增12原生/24方法另各单窗通过，已审43方法参照和三类源码变体仅核身份继承、不重跑。真实权重闭环另由上方集成行记证，不以历史补证提升为正式证据；不验收真实模型激活、runtime、完整层/模型、GPU或性能 |
| `tools/ckpt_ratio1_attention_runtime.py` 与 `df_ratio1_attention_runtime_ckpt_exec` | [RATIO1_ATTENTION_RUNTIME §5](RATIO1_ATTENTION_RUNTIME.md#5-layer20-绑定与知识路由)；复用 layer.20 二十张量绑定/wo_a 独立核验，从规范空状态经新参照和生产入口连续步进，比较完整有效状态、正式结果/池及同次 qr；ENV-A Debug/Release/core ASan+UBSan 合成证据，及受测 `66ede14` 源码外独立干净20方法合成和完整形状 formal_clean 五步真实六模式，证据与人工关口归 [P0061](../plan/p0061-ratio1-attention-runtime-closure.md) | ratio-1 Full 跨步状态的 checkpoint 集成，不新增数值 oracle | 历史合成五步、D/R/A/G/O/H=32/32/2/2/32/2、L/I64及96；L64 为独立组件期望，L96 明确沿已审上级 ref，不冒称独立算术。20方法有效覆盖跨三稳定窗24次方法执行：首窗17过、2方法5子例断言失败、1方法报告层级错误，仅修故障注入目标/转换旁路/返回包读取后补3方法；再补CLI自身显式严格 sanitizer 子环境并只验对应1方法。已过证据继承源码与助手身份，原始失败保留，非最终源码全套单窗复跑。实际连续空状态与完整有效前缀/正式池借用已求值，不是跨满窗、选择饱和或一般大池证明；沿已审生产边界。身份审阅补拒绝未列辅助函数替换并纳入两份直接fixture头；元数据/绑定/协议/身份故障为明确注入，原生短读为静态截断。开发微测曾使用内存fixture修补且部分无原始流，仅作诊断，不作干净证据。报告保留转换原始流，artifacts 未另存转换进程文件；临时转换载荷删除后保留身份/独立核验，环境工件0600。历史合成窗dirty=true、formal_clean=false；固定受测 `66ede14` 另以干净检出单窗通过20方法，不重标历史失败。正式真实限同快照layer.20完整形状、人工有限BF16输入p0..4/N1..5，规范空状态连续推进，池单块且全选，未跨满窗/块/选择上限；不是前步hidden连续输入、模型真实激活或质量证明。一次新五步编排参照供六模式复用，wo_a仅转换一次、67,108,864字节完整独立核验；普通每模式41,200项、trace47,600项，共266,400项载荷比较；一次转换及六执行共7子进程均rc0、stderr空。正式窗口formal_clean=true、dirty=false，内外身份稳定；803份源码、147份原生产物及预载/包装脚本起止核对，构建期产物变化不称恒定。ASan仅精确标记C++子进程且显式严格ASAN/UBSAN选项，父Python不预载；实际共享Git对象库的detached worktree，不称独立clone。身份核对不认证任意外部二进制构建来源；独立审计不重算数值。完整正式证据不替代最终人工验收，不验收完整层/模型、GPU或性能 |
| `df::attn::ratio1_attention_step` | [RATIO1_ATTENTION_RUNTIME §4](RATIO1_ATTENTION_RUNTIME.md#4-c-接口容量与存储)，直接上一级为已审 `ref/ratio1_attention_runtime.py`；同次双路新行与私有分段历史、完整外部联合预检、窗口与既有正式结果/池统一提交。ENV-A Debug/Release/core ASan+UBSan 新增原生、共享上级对照与实际源码变体证据及生产人工关口归 [P0061](../plan/p0061-ratio1-attention-runtime-closure.md) | 同契约 ratio-1 Full 跨步快路径 | 公共完整形状仅 p0 共享零权重实际消费，不是完整权重数值。上级对照限 D/R/O=32、L/I64及96、单/双头/组，p0..3 连续链及合成窗口p126～129、N511/512/513；不外推任意历史或最大上下文。12原生有效结果跨13次执行，19方法共享对照跨21次执行：首原生Debug合同因内部暂存exact-alias例外未拒绝而失败，仅新runtime补严格拒绝；首共享17过、1普通响应误取qr错误、1深拷贝重绑descriptor误报失败，修测试后只补2方法。已过结果继承原二进制/源码身份，非最终源码单窗全量复跑。新行错槽、窗口不滚动分别改变state载荷；旧行packed-only变体未检出，补packed及scale同用旧行后只改变hidden，复用已核相同请求和原正确响应，不重算上级或重跑正确执行器。原补证tuple/list比较多报字段，另以同类型JSON核对更正，原报告不回写；最终持久变体脚本与已测临时TU等价，不称脚本全套复跑。生产数值只来自上级ref，材料fixture间接导入独立expected定义但不执行其数值。原生真实wo_a极值晚失败、私有缩预算耗尽核state/完整out/观测保护及重试；完整MXCSR为普通/trace成功、拒绝、晚失败/耗尽的八代表模式，非全输入交叉。容量/别名/尾部、new族及256KiB栈为代表探针，不覆盖所有malloc或静态资源上界；未新增最终hidden Inf/NaN或自然新索引行上溢全链证明。首构建测试常量错误及未用变量告警保留，后增量无告警。最小提取影响的旧KV/Full公共消费与合同三配置12项通过；该窗仅内层rc0，因文档/未调用Python辅助改变，外层身份门禁rc2、全树不稳定，301份C++依赖源稳定仅作限定证据，不回写原窗。身份核对限已列依赖与起止快照，不认证全部导入/编译闭包。上述历史生产窗dirty=true、formal_clean=false；受测 `58b56f9` 另完成源码外干净三配置12新增原生、12必要直接回归和一次19方法共享对照。所有实际命令rc0，原外层因汇总解析rc1，现有结果经非数值严格核验通过，不回写原报告或复跑数值。`58b56f9`→`66ede14` 的src/include/ref共195份blob一致，生产证据按身份继承；真实权重证据由上方checkpoint行独立记证，不验收完整层/模型、GPU或性能 |
| `tools/ckpt_reindex_attention_runtime.py` 与 `df_reindex_attention_runtime_ckpt_exec` | [REINDEX_ATTENTION_RUNTIME §5](REINDEX_ATTENTION_RUNTIME.md#5-layer20layer24-绑定与知识路由)；复用两层36张量/双wo_a绑定，从规范空状态实际 Full runtime→Reindex runtime 连续步进，核双方完整有效状态、正式池/选择/共享前缀及同次qr。ENV-A三配置新增构建/精确注册/flags、28方法有效合成；受测 `2208820` 另完成源码外干净28方法单窗及完整形状 formal_clean 五步真实六模式，证据与人工关口归 [P0062](../plan/p0062-reindex-attention-runtime-closure.md) | 双runtime真实绑定与连续步进集成，不新增数值oracle | 合成限D/R/A/G/O/H=32/32/2/2/32/2、L/I64及96，九步/五步人工输入；源期望沿已审Full runtime，消费者期望用旧单步Reindex与测试独立窗口，不冒称独立Full算术。工具每步两runtime各一次，无工具代写状态。历史28方法有效覆盖跨三稳定窗58次执行：首28中8过，类型误列函数身份等导致20未过；修新工具清单后只补20，10过；profile缺键与单exe环境修补后仅补末10全过。原失败/身份保留，不称历史最终源码全套单窗通过；固定候选另于干净单窗28/28、无skip。身份/静态短读/协议故障均为明确负控，不冒称生产算术错误，hidden NaN仅比较器控制。源码/模块/关键callable/材料及必需fixture/默认执行器导入门禁不认证任意外部二进制来源。正式真实限同快照layer.20/24、两条独立人工有限BF16输入p0..4/N1..5，池单块[0]且全选；未跨满窗/块/选择上限，不是连续跨层hidden前向、真实激活或质量证明，长历史沿已审合成。一次新五步双runtime参照供六模式共享，双方wo_a各一次转换及67,108,864字节完整独立核验；普通每模式77,085项、trace89,885项，共500,910项字段比较（含每步六个标量元数据）。两转换加六执行共8子进程rc0、stderr空；原工具记录formal_clean=true、dirty=false，内外起止身份稳定，824源码/150原生产物及预载/包装脚本核对，非持续监控。独立审计发现CLI仅给标记ASan子进程预载，未显式ASAN/UBSAN严格选项；数值通过不等于严格正式验收，BLOCK-01须单独补证，不重标原报告。修正候选6132b71仅改工具标记子环境严格默认及弱值覆盖，旧28方法体继承，新增两profile方法与旧scoped直接回归三方法在干净单窗3/3；新增两方法在子进程运行前停止，仅证CLI分派/真实执行边界的环境构造，零编排参照/双方runtime求值，不充当实际sanitizer证据，不称30方法全套单窗。该候选另以原二进制、输入/绑定及已存参照，只补严格ASan普通/trace，77,085/89,885项且原三配置同模式响应逐字节一致；不重算attention参照、不重跑Debug/Release的attention普通/trace模式。工具除child_environment外150个AST项一致、199份生产blob一致；原临时转换载荷已删，补证重建双方wo_a各一次、完整独立核验并匹配原SHA，转换反量化求值不等于零数值。新窗四子进程（两转换/两ASan）rc0且stderr空，父Python不预载，严格选项仅ASan；源码/原生产物/输入/权重/预载起止稳定。原BLOCK-01及报告不回写，以新干净窗aggregate supplementation补足，独立非数值审计判定足以解除严格选项证据缺口，非新六模式全套formal run；新转换载荷保留供审计，原删除限制不重标。恢复前两窗因symlink路径表示及header哈希少前缀而在binding阶段零执行器失败，原失败保留；新窗无skip/非预期sanitizer。私密环境/raw0600。通用flags检查器未列新目标，本轮专项目标检查并独立核实际编译命令；detached worktree共享Git对象库、非独立clone。开发dirty=true/formal_clean=false不重标；独立审计不重算数值，正式证据不代替最终人工验收，不验收完整层/模型、GPU或性能 |
| `df::attn::reindex_attention_step` | [REINDEX_ATTENTION_RUNTIME §4](REINDEX_ATTENTION_RUNTIME.md#4-c-接口存储与提交)，直接上一级为已审 `ref/reindex_attention_runtime.py`；最小本层状态、共享前缀/池只读借用、联合预检及正式结果/窗口/进度统一提交。ENV-A Debug/Release/core ASan+UBSan 新增原生有效覆盖、28方法共享上级对照、三类实际生产源码变体及六项必要直接回归，证据和生产人工关口归 [P0062](../plan/p0062-reindex-attention-runtime-closure.md) | 同契约 ratio-1 Reindex 跨步生产 scalar | 公共完整模型仅共享材料 p0→1 与规范空状态零材料 p0 smoke；上级数值限 D/R/O32、单/双头、L/I64及96，空状态连续 p0..3、窗口p126～129、N511/512/513及N16401非连续池，不是真实模型激活或完整权重 parity。原生池内未选主 packed 与池外历史 PROT_NONE、容量/别名/尾部/地址、new族及小栈均为代表探针，非全部malloc或静态资源上界；普通/trace 成功、拒绝、真实wo_a晚失败及缩预算耗尽保持完整MXCSR的八代表模式，非全输入交叉。逐阶段失败保护/修正重试及原始流/身份核对不认证历史来源或跨调用参数身份。三变体分别仅改窗口、hidden及selected；选槽交换故意破坏升序，只证错误发布/消费检出，不称合法选择间差异；主旧行变体在共用消费TU，非新runtime自身错行实现。28方法共享对照单窗全过，无skip；原生12结果有效覆盖跨窗，Debug/Release合同首轮在非零分数探针失败，仅补正查询/权重材料后定向续跑失败及未到达后段，前段按未变函数身份继承。首消费编译错误、两个CTest摘要解析外层失败及原探针失败保留；最终仅收紧续跑CLI空参拒绝，重建合同并补三配置12拒绝，不重跑数值，不称最终源码全套单窗通过。继承已审参照，未受影响执行器/库保持原身份；起止快照非持续监控，逐调用门禁限登记依赖。上述开发证据dirty=true、formal_clean=false；固定50c7f45另完成源码外干净三配置12新增原生/六直接回归及一次28方法共享对照，dirty=false，测试期820源码与174产物身份稳定；Debug构建/flags/注册按首窗身份继承，首窗额外版本头门禁在测试前失败保留，次窗完成全部新增测试，仍formal_clean=false。未重跑独立参照套件或源码变体，运行上级ref是共享parity所需而非零参照求值。50c7f45→2208820的199份src/include/ref及十份相关生产/直接测试共209个blob一致，生产证据按身份继承、不重跑。未新增最终hidden Inf/NaN全链证明；完整形状正式真实交接由上方checkpoint行独立记证，不替代最终人工验收，不验收完整层/模型、GPU或性能 |
| `ref/reindex_attention_runtime.py` | [REINDEX_ATTENTION_RUNTIME §1～§3](REINDEX_ATTENTION_RUNTIME.md)；最小本层状态、当步共享双路/正式池只读借用、同次 qr 池内检索与正式结果/窗口共同返回；独立组件期望及 ENV-A 新增证据/人工关口归 [P0062](../plan/p0062-reindex-attention-runtime-closure.md) | 同契约 Reindex 跨步生产 scalar 的参照 | 数值限 D/R/A/L/G/O/H/I=32/32/2/64/2/32/2/64，空状态连续 p0..3，合成 p125～129、N513/514/521；公开完整模型只验固定形状路由，终点 C 只验拒绝。N16385/16401 虚拟历史执行池内快照/重建及消费，选择受控注入，非完整大池检索或任意自定义序列支持。陈旧当前主行、借错层窗口为实际错误材料；错选、错映射、常量主行及陈旧回写为接缝模拟，不滚窗为仅改新编排赋值的 AST 源码变体，均核完整错误结果及有效载荷差异，不是生产源码变体；三项增强材料使用零主 Q/强输出，索引仍实际计算。晚失败/认证耗尽为分别注入检索与消费阶段，不证明自然耗尽；未新增 Python 环境/MXCSR、最终 hidden Inf/NaN或正式 Full runtime→Reindex runtime 数值交接证据。31方法有效覆盖跨两稳定窗34次执行：首窗28过/3区分断言失败，仅增强失败方法材料和同材料正确基线后补3项通过；核心/独立期望/助手不变，已过方法及共享代码按 AST 身份继承，非最终源码全套单窗通过。原失败及源码/原始流保留，dirty=true、formal_clean=false；不代替参照人工审议，不验收 C++、真实权重/激活、完整层/模型、GPU或性能 |
| `ref/ratio1_attention_runtime.py` | [RATIO1_ATTENTION_RUNTIME §1～§3](RATIO1_ATTENTION_RUNTIME.md)；ratio-1 Full 显式单序列步进、同次双路新行当步可见、局部窗口推进及既有正式结果/池共同返回；独立组件期望与 ENV-A 新增验证证据及参照人工关口归 [P0061](../plan/p0061-ratio1-attention-runtime-closure.md) | 同契约 ratio-1 Full 跨步生产 scalar 的参照 | 数值限 D/R/A/L/G/O/H/I=32/32/1/64/1/32/1/64，从空状态连续 p0..3，另合成 p2/3、p127 首次窗口淘汰与 N513。公开完整模型仅受控路由，终点 C 只验拒绝继续调用；不外推最大上下文或一般大池裁剪。五类错误为独立期望侧实际错规则求值，改变 hidden、正式选择/池或窗口载荷，非 runtime/生产源码变体；两 stale 使用零 Q 强输出材料，另有同材料 runtime 正确基线对照。Reindex/Reuse 只验既有描述符展开/适配，未执行下游注意力；新索引合法编码重建非有限、晚失败与耗尽为显式接缝注入。Python 环境只证代表控制位、已有 sticky、局部 Decimal context 内容及 FTZ/DAZ；多调用后汇总检查，失败分支只测普通入口，未监测 getcontext 身份替换，不是完整 MXCSR 或逐结果/双入口保证。有效30方法跨三稳定窗33次执行：首窗26过、2方法区分断言失败、1方法辅助类型转换导致2个子例错误；第二窗仅补3方法通过，第三窗只增强材料正确基线1方法通过。核心与独立期望三窗不变，原失败及辅助/材料修补保留，非最终源码全套单窗通过。dirty=true、formal_clean=false；不替代参照人工审议，不验收 C++、真实权重/模型轨迹、完整层、GPU 或性能 |
| `ref/ratio1_reuse_attention.py` | [RATIO1_REUSE_ATTENTION §1～§3](RATIO1_REUSE_ATTENTION.md)；显式最新正式选择/共享主前缀与本层 SWA 的 ratio-1 Reuse，Full/Reindex 只读适配借用原槽、选中域预检/快照/解码、本层两项结果及最小观测共同返回；ENV-A 独立期望与新增验证，证据及参照人工关口归 [P0060](../plan/p0060-ratio1-reuse-attention-closure.md) | 同契约 ratio-1 Reuse 主注意力生产 scalar 的参照 | 实际数值为 D/R/A/L/G/O=32/32/2/64/2/32，另有单头/单组；代表 p0/1/3/7/8、窗口p126～129、N511/512/513/521，公开完整形状仅路由。N16385及上下文上限用虚拟主历史、固定选择证明未选中不读与选中消费，不是完整历史构造或任意自定义序列承诺。p1同次正式双路行→Full/Reindex→Reuse为小形状合成接线；N513选择差异由实际Full/Reindex求值产生，Reuse另用依差集构造的合成主历史/零Q强输出，非同次ratio1kv来源、checkpoint或连续hidden前向。旧Full选择、错槽多重集、源层局部窗口、漏共享、SWA偏移、主行常量及stale-current的接缝模拟在同材料正确/错误实际路径匹配独立期望并改变hidden；forward-base与bypass仅接缝差异，非实际生产源码变体。晚失败/认证耗尽为注入，合法预算192真实转交，注入attention Inf后由真实inverse拒绝，不证明自然极值链；Python环境仅trace成功代表控制/sticky及Decimal，非完整MXCSR，未新增最终hidden Inf/NaN数值证明。43方法有效覆盖跨三稳定窗48次方法执行：首窗37过/5方法6断言失败，次窗只补5项四过，末窗只补前向接缝；已过inverse子例原样提取继承，不重跑，不称最终源码全套单窗通过。原失败、材料修补及源码/原始流身份保留；外层方法清单/原始状态核非空完整无skip，脚本原生unittest不自行拒零匹配/skip。dirty=true、formal_clean=false；不替代参照人工审议，不验收C++、真实权重/模型激活、runtime、完整层/模型、GPU或性能 |
| `ref/reindex_attention.py` | [REINDEX_ATTENTION §1～§3](REINDEX_ATTENTION.md)；显式源池/共享双路历史与本层 SWA 上的 ratio-1 Reindex 主体，同次 qr 驱动池内重检索、选中主行紧凑消费与 hidden/current KV/正式全局选择统一返回；独立期望与 ENV-A 新增验证，证据及人工关口归 [P0059](../plan/p0059-reindex-attention-closure.md) | 同契约 Reindex 主注意力生产 scalar 的参照 | 实际数值限 D/R/A/L/G/O/H/I=32/32/2/64/2/32/2/64，p0/1/2/3/7/8、合成窗口p126～129、N513/521；公开完整模型仅 wrapper 路由，非完整权重数值。N16385/16401与上下文上限虚拟历史为1主头/1索引头、受控选槽：实际池内快照/索引重建、池外不读及选中主行消费，不是完整大池检索；大池错映射以同材料正确/错误实际路径匹配独立期望，正式选择不变、hidden 改变。主行常量/漏接/误用源选择也改变 hidden，qr 串线另改 selected；forward-base与stale/bypass仅接缝差异，unoffset仅p7连续选择。均为参照接缝模拟，非实际生产源码变体。最终 hidden Inf/NaN为构造末端求值，晚失败/认证耗尽为阶段注入，不证明自然全链可达；Python环境仅代表控制位/已有sticky与Decimal隔离，非完整MXCSR。p0/1正式双路行/源池交接为小形状合成材料，不是checkpoint或连续hidden前向。独立数学期望常规路径假定全合法小历史，不承担有界读域证明。证据跨三稳定窗，保留首窗辅助失败、latest错形状假绿及定向修补；inverse已过子例继承，不重跑，不称最终源码全套单窗通过。不替代参照人工审议、formal_clean、C++、layer.24真实权重/模型激活、runtime/Reuse、完整层/模型、GPU或性能 |
| `ref/ratio1_attention.py` | [RATIO1_ATTENTION §1～§3](RATIO1_ATTENTION.md)；显式 SWA/同源双路历史的 ratio-1 Full 主体，当前行可见、同次 qr/检索、紧凑主行消费及 hidden/current KV/selection 共同交付；独立期望、ENV-A 新增验证与参照人工关口归 [P0058](../plan/p0058-ratio1-attention-closure.md) | 同契约 ratio-1 Full 主注意力生产 scalar 的参照 | 数值限 D/R/A/L/G/O/H/I=32/32/2/64/2/32/2/64 的代表位置 p0/1/2/3/7/8、合成 p126～129 及 N521 截断消费；N513 qr 串线改变正式选择，公开完整模型仅 wrapper 路由，非完整权重数值。三类主 KV 接缝模拟完成错误求值并改变 hidden，非实际源码变体；偏移错误只证 p7 连续 selected，池容量规则继承旧证明，不外推大池完整求值。本行独立参照阶段历史为合成材料，不认证来源；正式上游行贯通及完整形状真实权重另由上方 checkpoint 行记证。最终 hidden Inf/NaN 为构造 wo_b 极值的真实末端求值，后继非有限拒绝为阶段注入，不证明自然全链可达；本阶段未验证组合认证耗尽。Python 环境只证代表控制位、已有 sticky 与 Decimal 隔离，非完整 MXCSR。有效证据跨三稳定窗，首窗测试辅助误报及定向补证保留，非最终源码全套单窗通过；不代替人工审议、formal_clean、C++、layer.20 真实权重/模型激活、runtime/缓存、Reindex/Reuse 主体、完整层/模型、GPU 或性能 |
| `ref/ratio1_kv.py` | [RATIO1_KV §1～§3](RATIO1_KV.md)；同次未旋转 latent 与当前位置 YaRN 因子共享、索引先于主路、双配置正式编码及成功后返回；独立接缝/重建期望与 ENV-A 新增验证，证据及参照人工关口归 [P0057](../plan/p0057-ratio1-kv-closure.md) | 同契约 ratio-1 双路行生产 scalar 的参照 | 数值限 D/L/I=32/96/64 与32/128/96、p0/1/2/7/8及C−1代表材料；完整模型仅公开 wrapper 路由，非完整权重求值。九类模块接缝错规则在同例正确基线后完成普通/trace错误求值，差异可仅在接缝，不等于实际 C++ 源码变体或全部 BF16 旁路。非有限接缝、极值 latent/索引旋转及主幅值越界为明确注入，索引合法重建 Inf 与主路失败不发布由真实后继组件验证，不证明自然全链可达或自然输入旋转跨阈值；认证耗尽为实际私有缩预算。元数据防提前快照、五材料跨调用重快照及报告保护定向补证；Python 环境为八组控制位/已有 sticky 与 Decimal 隔离，非完整 MXCSR。有效证据跨两稳定窗，审阅辅助修复与覆盖补强留存，非最终源码单窗全套通过；不替代人工审议、formal_clean、C++ 生产、layer.20 真实权重/模型激活、主注意力、历史/cache/runtime、完整层/模型、GPU 或性能 |
| `ref/ratio1_index_k.py` | [CANDIDATE_INDEXER §1～§3](CANDIDATE_INDEXER.md)；BF16 wkv/RMSNorm latent、wk/k_norm、当前位置 YaRN 与索引 FP4 正式行；ENV-A 独立接缝期望和新增验证，参照证据及已通过的人工审议归 [P0055](../plan/p0055-candidate-indexer-closure.md) | 同契约 ratio-1 索引行生产 scalar 的参照 | 数值限 D/L/I=32/64/64、I=96 的代表输入、p0/7/8，公开完整模型仅 wrapper 路由。八类接线错误完成求值并改变正式编码或接缝，wkv 截断另要求 projected 位不同；非有限拒绝为逐阶段注入与后继屏障，有限极值旋转接缝注入后由真实量化产出可重建 Inf 的合法编码，不证明自然全链可达。Python 环境为普通成功的代表控制位/已有 sticky 与 Decimal 结果隔离，非完整 MXCSR 或全部失败路径。工作树证据跨稳定窗，错误的全正零附加断言已定向修复，非最终源码单窗全套通过；不验收 C++、layer.20 真实权重/激活、主 KV、状态/缓存、完整注意力/层/模型、GPU 或性能 |
| `df::attn::reindex_indexer` | [REINDEX_INDEXER §4](REINDEX_INDEXER.md#4-c-接口存储与交付)，直接上一级为已审 Reindex 参照；完整历史布局/地址预检、仅池内内容校验/打分、调用方工作区与正式全局槽借用 span、普通/trace 共核心。ENV-A Debug/Release/core ASan+UBSan 新增消费/合同/环境、共享上级对照及实际源码变体，生产证据与审议归 [P0056](../plan/p0056-reindex-indexer-closure.md)；受测提交 `88b0f97` 另完成源码外独立干净三配置新增增量 | 同契约 Reindex 检索快路径 | 公共完整模型仅 zero/shared 权重 p0→1 结构 smoke，非完整权重独立 parity。上级数值限 D/R=32、H2/I64 与 I96 代表位置、N511/512/513、H1/I64 的 N2049 和 N16385 真实池内打分；大池正负零/负分/非 identity 全局选择另为共核心合成分数。N32768、H1/I128 的 PROT_NONE 共享历史仅普通路径，合法池内实际读取/解码/打分；池外非法编码不拒绝，不认证来源或整条链常量成本，不证最大上下文。容量逐字段零/required−1、typed alias/尾部、防读、新分配族与小栈均为代表探针，不拦截全部 malloc。普通/trace 成功、外部拒绝、生成非有限及私有缩预算耗尽保持完整 MXCSR 的代表模式；不是全部自然轨迹。三类源码变体分别改变 selected、池分数、Q旋转/编码接缝，后两类不宣称 selected 改变。工作树有效证据跨窗，编译失败、测试 nothrow 分配不匹配与定向修复保留；部分 C++ 窗口仅非参编 Python 脚本改变，依赖域稳定不冒称全树稳定；历史工作树不替代独立干净证据；受测提交 `88b0f97` 的新增消费/合同/环境及22方法共享上级对照另于独立干净稳定窗通过，不重跑已审独立参照或源码变体。layer.24 权重由下方集成行单独记证；不替代最终人工验收、主 KV/attention/Reuse、会话/完整模型、GPU 或性能 |
| `tools/ckpt_reindex_indexer.py` 与 `df_reindex_indexer_ckpt_exec` | [REINDEX_INDEXER §5](REINDEX_INDEXER.md#5-layer20layer24-真实绑定与知识路由)；同快照 layer.20 源十/层24消费六张量精确绑定、有界读取及编码校验，每步双方实际 qr、执行器自己的正式索引行/历史、源 CandidatePool 直接交给本层 Reindex；一次新公开组合参照共享三配置普通/trace。ENV-A 新增21项合成与完整模型五步工作树真实六模式，以及受测提交 `88b0f97` 的独立干净三配置新增增量和 formal_clean 真实六模式证据归 P0056 | ratio-1 源池→Reindex 的真实权重索引侧集成，不新增数值 oracle | 真实仅人工双 BF16 序列 p0..4、N1..5、B1；所测双方 qr 与源/消费分数均非零有限，选择为全部可见槽，池为单块[0]。未跨真实块或 top-k/池容量截断，不替代已审合成裁剪；合成小形状 D/L/I/R/H=32/64/64/32/2 与 I96，九步另跨首块。每个执行器独立生成自己的共享材料，非参照注入或 layer21～23 hidden 连续前向；人工输入不是真实模型激活。历史工作树真实窗 dirty=true、formal_clean=false；独立干净正式窗另对同一受测提交取得 dirty=false、formal_clean=true、身份稳定，不替代最终人工验收。合成有效证据跨三稳定窗，初始三项辅助断言失败、协议负例首行误拒假绿及精确 source 错误码定向修复均保留，不追认为历史最终源码单窗全过；受测提交 `88b0f97` 的21项新增集成另于独立干净单窗全过。两次真实运行各求一份新参照，旧报告非数值真值。修复后的协议负例先运行合法独立请求，再要求具体诊断；consumer 编码/定点短读分别要求 payload/short_read 与张量上下文，文件截断只算 header incomplete_buffer。共享成功覆盖三配置六模式，负例主要首执行器；真实 chain_calls 为编排记录，合成另以实际 profile 核一次 oracle 与嵌套组件次数。原始流/输入/载荷/源码/模块/关键 callable/执行器身份保留；测试 summary 只有末端身份且缺 fixture，以外层起止指纹为准。不认证来源或任意外部二进制构建、全部深层 callable/后代超时，不验收主 KV/attention/Reuse、会话/完整层/模型、GPU 或性能 |
| `ref/reindex_indexer.py` | [REINDEX_INDEXER §1～§3](REINDEX_INDEXER.md)；ratio-1 正式候选池结构校验、仅池内索引 K 快照/有限性校验/重打分及全局裸槽选择，复用已验收 Q/混合权重/逐行算术；独立接缝期望、全局掩码选择等价、正式共享交接及 ENV-A 新增证据与审议归 [P0056](../plan/p0056-reindex-indexer-closure.md) | 同契约 Reindex Indexer 生产 scalar 的参照 | 真实数值为 D/R/H/I=32/32/2/64、I96 代表输入及 N511/512/513，另 H1/I64 的 N2049 实际解码/打分；公开完整模型仅 wrapper 路由。N16384/16385/16393 的池容量/非连续裁剪、池外高分、全局掩码等价与 K512 零/负分同分为合成分数接缝，非大池完整 Q→逐行点积。N16401 及上下文上限 N1048576 的虚拟历史实际校验/快照/解码且只读取池内字节一次，但 Q/score 受控，不证最大位置真实 YaRN 或整条链常量成本。p0/1 正式行→source 普通池→consumer 交接为小形状人工双输入、实际双方 qr，非真实权重/完整层激活；错误可见性与受控映射/顺序变体完成核心求值改变正式输出，tail 使用复制末行的定义性合成材料，非未来越界读取；旧算术变体继承前置证明。失败/认证耗尽为阶段注入；Python 环境仅代表控制位/已有 sticky 与 Decimal 隔离，非完整 MXCSR。有效证据跨稳定窗，附加不等断言失败及定向补证保留，非最终源码单窗全过；不验收 C++、layer.24 真实权重/来源认证、主 KV/attention/Reuse、会话/完整模型、GPU 或性能 |
| `ref/candidate_indexer.py` | [CANDIDATE_INDEXER §1～§3](CANDIDATE_INDEXER.md)；ratio-1 完整历史 Full 打分，同分数正式槽选择与有界块 ID 池；独立期望、块边界/错误求值及 ENV-A 参照证据及已通过的人工审议归 P0055 | 同契约候选池生产 Indexer scalar 的参照 | 真实小链限 D/R/H/I=32/32/2/64、所测 N≤24；正式行/qr 交接仅同形状两步人工材料，非真实权重。K511/512/513 和 B2047/2048/2049（含不满/刚满低分最新块）为直接选择 helper 合成分数求值，不是大历史完整 Q→N 行打分；池与 top-k 反推、块聚合/pin/排序错误在该层检出。七类核心接线错误及 ratio-2 历史误用完成小链错误求值，部分差异只在接缝；旧打分/选择算术沿 P0051，不复证全部变体。生成后非有限及认证 ArithmeticError 为阶段注入，不证明自然耗尽；全部历史有限性含仅末行重建 Inf 的前置拒绝。源码窗与 Python 环境边界同上行，新增交接曾因辅助缺导入在数值前失败后定向补证；不验收 C++、真实激活/来源认证、Reindex 消费、缓存/runtime、完整注意力/模型、GPU 或常量检索成本 |
| `df::attn::ratio1_index_k` | [CANDIDATE_INDEXER §4](CANDIDATE_INDEXER.md#4-c-接口与交付)，直接上一级为已审 `ref/ratio1_index_k.py`；显式单 token 索引行、联合预检、工作区暂存及正式编码/观测统一提交；ENV-A Debug/Release/core ASan+UBSan 新增消费/合同/环境和共享对照，以及受测提交 `77174de` 的独立干净三配置新增增量；证据及最终人工验收归 P0055 | 同契约 ratio-1 索引行快路径 | 公共完整模型为 zero/shared 权重 p0→1 smoke，非完整权重独立数值 parity。上级对照限 D/L/I=32/64/96、p0/7/8，正式交接另用 I64 两步人工材料；首执行器正式行驱动各配置的共同检索请求，qr 由真实 FP8 投影/RMSNorm 参照生成，非 C++ 上游 qr 或各执行器独立轨迹。PROT_NONE、typed alias、全观测尾部/无效工作区尾部及 new 族/小栈为代表类，不拦截全部 malloc，不证明任意维度资源或完整地址极限链。完整 MXCSR 为普通/trace 成功、外部拒绝、构造运行失败与缩减预算耗尽的代表八模式及已有 sticky；不证明全部自然轨迹。YaRN 锚点源码变体完成求值并改变正式 packed。历史工作树证据跨窗，编译修复及封存器误拒保留；受测提交 `77174de` 的新增 scalar/合同及集成增量另为独立干净单窗通过，不重跑已审参照或源码变体，不追认历史门禁，不代替最终人工验收；layer.20 权重集成由下方专行记证；模型激活、主 KV、缓存、完整注意力/模型、GPU 与性能未覆盖 |
| `df::attn::candidate_indexer` | [CANDIDATE_INDEXER §4](CANDIDATE_INDEXER.md#4-c-接口与交付)，直接上一级为已审候选池参照；ratio-1 全历史打分、正式 selected 与 pool 双产物、普通/trace 共核心及成功后统一提交；ENV-A 三配置共享对照、C++ 合同/完整 MXCSR、实际源码变体及 Full 私有提取接缝的直接回归，另完成同受测提交的独立干净三配置新增增量；证据及最终人工验收归 P0055 | 同契约候选池 Indexer 快路径 | 公共完整模型仅 zero/shared 非空 p0→1 smoke。完整打分上级对照限 D/R/H/I=32/32/2/64、I96 代表位置，包含 N511/512/513；B2047/2048/2049 的 N16376/16384/16385/16392、低分最新块与±0 tie 是共核心 pool helper 合成分数，不是大历史完整 Q→N 打分。ratio-2 行映射变体实际改变分数，漏 pin 变体在 B2049 改变仍合法的正式池，错误 max tie 变体只改变块分数原始零符号，不要求池成员不同。存储/资源/MXCSR、工作树及未验收边界同上行；全部 N 历史前置重建/打分仍为线性工作，不认证历史来源，不验收 Reindex 消费或常量检索成本。历史数值窗持久封存 143 份 invocation metadata 与对应 429 份原始流，另两个临时 capture 正控的 raw 退出删除，非全部子进程持久归档。旧 scalar 无完整 exe 起止 guard；旧源码变体 compile 捕获为文本（本次八组双流均空），compile hash 与执行归档 hash 一致，逐 invocation sources 为空而借全源码窗口起止指纹覆盖。后补 bytes/身份 guard 仅以 fake/helper 定向验证，不追认历史门禁，不称真实 compiler timeout/OSError 动态覆盖 |
| `tools/ckpt_candidate_indexer.py` 与 `df_candidate_indexer_ckpt_exec` | [CANDIDATE_INDEXER §5](CANDIDATE_INDEXER.md#5-layer20-真实绑定与知识路由)；同快照 layer.20 十张量的原始 BF16/FP8 绑定与有界读取，每步实际正式索引行追加、同 x 生成 qr、完整当前历史检索及 selected/pool 发布；一次新组合参照共享三配置普通/trace。ENV-A 25 项新增合成、完整模型五步工作树真实六模式，以及受测提交 `77174de` 的独立干净三配置新增增量和 formal_clean 真实六模式证据及最终人工验收归 P0055 | layer.20 ratio-1 索引源与候选池的真实权重集成，不新增数值 oracle | 真实仅人工 BF16 输入 p0..4，N=1..5、B=1，本层选择为全部可见槽、池为单块 [0]；所测 qr、历史分数及块分数非零有限。未跨真实块/512 槽/2048 块截断，不能替代已审合成边界，不证明极值自然全链可达。各执行器独立使用自身正式行构造历史，qr 由 C++ 正式 FP8/RMSNorm 生成；Python 上级只供比较，非注入历史。十份载荷/读取区间、输入、源码/模块/关键 callable 与执行器身份在窗内稳定；历史 worktree 为 dirty=true、formal_clean=false；独立干净正式窗为同一受测提交、dirty=false、formal_clean，身份稳定，不替代最终人工验收。合成主成功以实际 entry profile 核一次编排，组件别名内部调用计入 FP8/RMS 总数；真实 chain_calls 为编排记录，不称内部全调用逐项审计。绑定/故障主要首执行器，主成功与真实六模式覆盖三配置，响应篡改只证协议/比较器，非新算术变体。历史有效合成跨三稳定窗，导入 selfguard 的 marshal 表示误拒及两项测试辅助失败定向修复、原报告保留；受测提交的25项新增集成另于独立干净窗全过，不把历史跨窗重写为单窗。两次真实运行各自求一份新参照，不拼接旧报告；原始进程字节可持久归档，部分临时 helper 材料退出删除，不称所有负例持久 raw 完备。source-only/selfcode 与关键入口冻结不认证任意深层 callable、外部二进制来源或全部后代超时回收。人工输入不等于模型激活/完整层轨迹；不验收来源认证、Reindex、会话/缓存、主注意力/完整模型、GPU 或性能 |
| `ref/full_indexer.py` | [INDEXER §1～§3](INDEXER.md)；显式完整历史上的单 query ratio-2 Full 检索，qr/x 双输入、YaRN Q/FP4 重建、BF16 阶段打分及确定性 top-k；独立接缝期望、完成错误求值、联合快照与失败传播，证据及审议归 [P0051](../plan/p0051-full-indexer-closure.md) | 同契约 Full Indexer 生产 scalar 的参照 | C++ 生产、layer.2 真实权重/模型激活、缓存来源/生命周期、候选池与 Reindex/Reuse、完整 CSA2/整层及 GPU 等价。非空完整算术限 D/R/H/I=32/32/2/64、I=96 的代表输入及所测位置；511/512/513 行截断为合成材料，非全上下文穷举。公开 5120/1280/32/128 仅真实空历史校验，不代替非空完整形状数值链。H=3 归约、中点/溢出及 signed-zero 选择为直接接缝；Q 极值/scale254 为强制阶段注入，不证明上游自然可达。九类全链接缝错误、一类完成组延迟可见错误与三类直接 BF16 落点变体完成求值；两类 drop-B 仅测试侧错规则对照，不算被测核心变体，部分差异仅接缝可见。Python 环境为非零代表样本的控制位/已有 sticky 与 Decimal 隔离，不承诺完整 MXCSR；有效窗汇总非单窗全过，工作树证据不替代 formal_clean 或人工审议 |
| `df::attn::full_indexer` | [INDEXER §4](INDEXER.md#4-c-接口与存储)，直接上一级为 `ref/full_indexer.py`；完整模型单 query Full 检索、联合预检、caller-owned 工作区、无递归 heap 选择及整体提交，私有同核心观测；ENV-A 工作树及独立干净三配置新增六入口、19 项多执行器对照，以及已审六类实际源码变体证据，审议归 P0051 | 同契约 Full Indexer 快路径 | 独立干净证据不代替人工验收；真实权重绑定由下一行单独记证，不代表模型激活、缓存历史、CSA2/整层、GPU 或性能。公共 5120/1280/32/128 的 N=1、2 为非空实际执行/尾部检查，非独立数值 parity；上级对照限 D/R=32、H=2/3、I=64/96 与代表位置、511/512/513 行，非全输入/上下文穷举。别名/PROT_NONE 为代表类，移除不合法 SIZE_MAX span 后不据此宣称极限地址运行覆盖。new/new[] 普通/对齐探针非 malloc 全拦截，代表小栈非全维静态界证明；MXCSR 八模式普通/trace 成功、外部拒绝、数值失败和耗尽，非零 sticky 另限 trace 成功。旧共享数值组件未改，已审参照不重跑；变体保留 parsed responses 与严格执行成功判据，未逐子进程独立封存原始 rc/stdout/stderr。工作树有效窗汇总不替代 formal_clean 或人工审议 |
| `tools/ckpt_full_indexer.py` 与 `df_full_indexer_ckpt_exec` | [INDEXER §5](INDEXER.md#5-layer2-真实绑定与知识路由)；同快照 layer.2 十一张量的精确存储/FP8 scale 绑定，人工 BF16 序列中正式状态/latent/双路行组成连续索引历史，末步正式 wq_a/RMSNorm 得 qr 并检索；一次新组合参照供三执行器普通/trace，比较上游正式产物、qr、历史、索引及必要接缝。ENV-A 23 项合成、工作树及独立干净 formal_clean 真实六模式证据与审议归 P0051 | layer.2 上游到 Full Indexer 的真实权重集成入口，不新增数值 oracle | 工作树证据非正式；独立干净正式窗 dirty=false、身份稳定，不替代人工验收。真实序列仅五步、两完成组及 pending 尾部，末步 p=4 的两行检索；所测 qr/Q/混合权重及最终两分数均非零有限，两分数异号，不据此验收全链 Inf/负零可达。不足 top-k 时全选，不能代替大历史真实截断证明或全输入/位置覆盖。输入为人工激活，不证明真实模型激活、历史来源/跨步事务、持久缓存、候选池/Reindex/Reuse、CSA2/整层、加载器、GPU 或性能。直接合成绑定/拒绝主要首执行器，多执行器报告及真实六模式覆盖三配置，不称每负例三路执行。dirty/source captured-digest 为 helper 守卫负控，非完整 formal run 或真实文件 mutation；透明包装核顶层 oracle_steps 单次及 query 返回字段，非内部逐组件调用计数。响应篡改只证协议/比较器，非实际算术变体；原始进程字节与身份边界保留，不认证任意外部二进制构建来源或全部后代超时回收 |
| `ref/compressed_kv.py` | [COMPRESSED_KV §1～§3](COMPRESSED_KV.md)；同一 pre-RoPE latent 的 BF16 wk/RMSNorm、共享组首 YaRN 因子、双配置 FP4 编码与位置归属，独立接缝/重建期望、完成错误求值、联合快照与失败传播；证据及审议归 [P0050](../plan/p0050-compressed-kv-closure.md) | 同契约双路压缩行生产 scalar 的参照 | C++ 生产、layer.2 真实权重/模型激活、缓存生命周期、Indexer Q/打分/top-k、CSA2/整层及 GPU 等价。数值链限 L/I=96/64、128/96 和公开 512/128 人工稀疏权重代表输入，固定 d=64，位置为所测组首及上下文终点，非全位置/全输入穷举；Compressor 五步贯通为小隐藏维合成材料。部分错误仅接缝可区分；未认证历史来源或跨步事务。Python 环境验证控制位、已有 sticky 及 Decimal 隔离，不承诺完整 MXCSR，也不外推反量化组合；工作树证据不替代 formal_clean 或人工审议 |
| `df::attn::compressed_kv` | [COMPRESSED_KV §4](COMPRESSED_KV.md#4-c-接口与整体提交)，直接上一级为 `ref/compressed_kv.py`；固定双路编码、组首/槽号、联合预检及暂存后整体提交，私有同核心 BF16 接缝；ENV-A 独立干净三配置新增增量、已审实际源码变体及受影响 RoPE 直接回归，证据及审议归 P0050 | 同契约双路压缩行快路径 | 工作树不替代独立干净验收；layer.2 真实权重由下行单独记证。公共完整形状为全一/单位列及人工稀疏材料，私有 parity 为所测 96/64、128/96 与边界形状；错误可仅改变接缝。别名/防读为代表类，非全部地址/存储组合；成功 new/new[] 含对齐探针非 malloc 全面拦截，代表栈探针非静态全域容量证明。完整 MXCSR 矩阵用普通/trace 成功/外部拒绝/数值失败/耗尽代表样本，不外推反量化组合。缓存、检索、CSA2、真实模型激活、GPU 及性能边界同参照行 |
| `tools/ckpt_compressed_kv.py` 与 `df_compressed_kv_ckpt_exec` | [COMPRESSED_KV §5](COMPRESSED_KV.md#5-layer2-绑定与知识路由)；同快照 layer.2 的 Compressor 三张量及 indexer wk/k_norm，BF16 字节/精确拓宽，完整模型形状人工输入下实际状态与 latent 连续贯通；普通/trace 的状态、双路编码/位置/接缝及既有 BF16 重建对照一次新参照。ENV-A 合成、独立干净新增增量及 formal_clean 三配置六模式证据归 P0050 | layer.2 Compressor 到双路压缩行的真实权重集成入口，不新增数值 oracle | 工作树非正式证据不替代 formal_clean 或人工审议；真实序列从空状态覆盖两个完成组及 pending 尾部，非全位置/全输入。所测 latent/四接缝无零或非有限值，既有反量化重建含正负零、无 Inf，不据此验收全链 Inf。响应篡改仅证明协议/比较器，非实际算术变体；支持代码源码身份不认证任意外部二进制构建来源。不证明真实模型激活、历史来源/跨步事务、持久 cache、Indexer Q/打分/top-k、CSA2/整层、加载器、GPU 或性能 |
| `df::attn::compressor_step` | [COMPRESSOR §4](COMPRESSOR.md#4-c-接口与整体提交)，直接上一级为 `ref/compressor.py`；固定 ratio-2 投影/池化、显式状态及成功后提交，私有同核心接缝、ENV-A 独立干净三配置新增增量与已审实际源码变体；证据与审议归 P0049 | 同契约 Compressor 快路径 | 工作树不替代独立干净验收；layer.2 真实权重由下一行单独记证。公共完整形状仅共享零投影权重两步，数值 parity 为 D/L≤8 的代表形状；别名/防读为代表类，PROT_NONE 未覆盖 pending；new/new[] 普通/对齐探针非 malloc 全面拦截，固定小栈探针非全维静态界证明。MXCSR 在 tiny 普通/trace 成功/拒绝/运行失败的代表样本检查；其余参照行及全局边界不变 |
| `tools/ckpt_compressor.py` 与 `df_compressor_ckpt_exec` | [COMPRESSOR §5](COMPRESSOR.md#5-layer2-绑定与知识路由)；同快照 layer.2 的 BF16 wkv/wgate/norm、逐元素精确 FP32 拓宽核验、完整模型形状人工有限 BF16 序列与实际返回状态跨步传递，普通/trace 对照一次新参照；ENV-A 的合成及 formal_clean 真实证据与审议归 P0049 | layer.2 ratio-2 Compressor 真实权重集成入口，不新增数值 oracle | 合成与工作树不替代 formal_clean 或人工验收；真实样本从初始状态经过两个完整组和一个 pending 尾部，不是全部上下文位置/输入穷举。该样本仅完成组状态清零实际含正零，投影/池化/latent 无正负零，所有字段无 Inf，不据此验收最终 Inf 或负零样本；不证明模型激活、状态历史认证、RoPE/FP4/cache/Indexer、完整 K-A3/CSA2/整层、生产加载器、GPU 等价或性能。响应篡改仅证明协议/比较器，不替代已审实际算术错误求值证据 |
| `ref/engram.py` | [ENGRAM §1～§3](ENGRAM.md#1-材料与责任边界)；显式有序行材料的反量化、wkv、门控与残差更新，同次阶段及独立期望，证据与审议归 [P0045](../plan/p0045-engram-consumption-closure.md) | 同契约 layer.1 单 token Engram 消费生产 scalar 的参照 | 生产入口、完整形状真实权重消费、token→hash 或真实激活、layer.1 Block、其他层、缓存、加载器、GPU 等价与性能；小尺寸真实链与完整形状受控探针分开，不证明全链极端值可达 |
| `df::attn::engram_consume` | [ENGRAM §4](ENGRAM.md#4-生产接口与提交)，直接上一级为 `ref/engram.py`；完整形状公共消费、联合预检、残差/观测成功后提交及资源/环境，证据与审议归 P0045 | 同契约 layer.1 Engram 消费快路径 | 完整真实 checkpoint 消费、token→hash、真实激活及 layer.1 整层；私有小尺寸 parity 不代替完整层权重，工作树不代替正式干净验收；其他边界同参照行 |
| `tools/ckpt_engram.py` 与 `df_engram_ckpt_exec` | [ENGRAM §5](ENGRAM.md#5-固定层绑定与知识路由)；layers.1.engram 同行 weight/scale、有界读取及完整 wkv/q/k，人工残差与显式行号贯通消费，结果/接缝对照一次新参照；合成及正式证据归 P0045 | layer.1 Engram 消费真实权重集成入口，不新增数值 oracle | 合成/工具交付不替代 formal_clean 真实验收；真实行消费不证明桶段归属、token→hash 或真实激活，不覆盖 layer.1 Block、layer.14、加载器或完整 K-G1/模型 |
| `ref/two_layer_forward.py` | [TWO_LAYER_FORWARD §1～§2](TWO_LAYER_FORWARD.md#1-输入与连续接线)；实际双层残差/pre 传递、独立接缝期望、联合快照及失败传播，证据与审议归 [P0047](../plan/p0047-two-layer-forward-closure.md) | 同契约固定双层生产 scalar 的参照 | C++ 生产、真实权重/激活、token/hash、连续缓存/完整模型及质量；真实链仅小尺寸 p=0/1，完整形状与 p=127/128 为受控接线，非有限边界为注入，不证明全链可达；环境仅共同 Python 边界的代表采样，不承诺完整 MXCSR；其余全局边界见本表末说明 |
| `df::block::two_layer_forward` | [TWO_LAYER_FORWARD §3](TWO_LAYER_FORWARD.md#3-c-接口与整体提交)，直接上一级为 `ref/two_layer_forward.py`；双层联合预检、实际残差/pre 接线、整体提交及独立干净三配置增量，证据与审议归 P0047 | 同契约固定双层快路径 | 工作树不替代正式干净验收或真实权重。公共完整形状消费用共享零载荷；数值对照为缩小矩阵且固定模型 heads/head_dim，覆盖 p=0/1/128；合成绑定样本为 p=65。别名/防读为代表类，非逐全部写区组合；完整 MXCSR 模式用 tiny 零权重及 Engram runtime 代表，成功 new 计数非 malloc 全面拦截，动态栈探针非静态界证明；未证明跨层 Inf 全链可达或最终 Inf/符号零实际样本，其余边界同参照行 |
| `tools/ckpt_two_layer_forward.py` 与 `df_two_layer_forward_ckpt_exec` | [TWO_LAYER_FORWARD §4](TWO_LAYER_FORWARD.md#4-双层真实绑定与知识路由)；同快照分层身份、完整专家表、选定行/同行 scale、有界映射、双 wo_a 转换及一次新双层参照；合成及 formal_clean 正式证据与审议归 P0047 | 固定双层真实权重集成入口，不新增 oracle | 正式样本为 p=65 的人工文本输入，未绑定视觉 bias，实际结果未覆盖最终 Inf 或正负零；不证明 token/hash、真实激活/连续缓存或质量。完整专家表绑定不等于未选专家全部求值，其他层/完整模型及 GPU 边界不变；工具支持与合成不单独替代正式证据审议 |
| `ref/layer1_block.py` | [LAYER1_BLOCK §1～§2](LAYER1_BLOCK.md#1-输入接线与结果)；显式材料上的 Engram 前缀与纯 SWA 实际组合、独立接缝期望、三个正式结果、联合快照及失败传播，证据与审议归 [P0046](../plan/p0046-layer1-block-closure.md) | 同契约 layer.1 单 token 完整层生产 scalar 的参照 | C++ 生产、完整模型形状真实权重层、token→hash/行选择、真实激活/连续缓存、多层/完整模型、压缩索引、加载器、多模态、GPU 等价与性能；小尺寸真实链仅覆盖所测形状与位置，窗口边界及完整模型形状为受控接线，Inf/NaN 接缝注入不证明全链可达，Python 不承诺完整 MXCSR |
| `df::block::layer1_block` | [LAYER1_BLOCK §3](LAYER1_BLOCK.md#3-c-生产接口与整层提交)，直接上一级为 `ref/layer1_block.py`；完整形状公共消费、实际 Engram/Attention/FFN 接线、联合预检和整层提交，含独立干净三配置增量，证据及审议归 P0046 | 同契约 layer.1 单 token 完整层快路径 | 真实权重由下一行单独验收，不证明 token→hash/真实激活或多层；私有小尺寸 parity、共享零载荷的公共全形状消费分别记证。运行失败覆盖 Engram 内部行反量化与后段 FFN mHC，不证明 Engram 成功输出 Inf 后拒绝或最终 Inf 整链成功；认证预算仅 Engram sigmoid/SWA exp，别名/防读为代表类，动态栈探针非全维静态证明；其余边界同参照行 |
| `tools/ckpt_layer1_block.py` 与 `df_layer1_block_ckpt_exec` | [LAYER1_BLOCK §4](LAYER1_BLOCK.md#4-layer1-真实绑定与知识路由)；layers.1 文本路径联合字节绑定、所选行/同行 scale 与 descriptor 区间映射，完整专家表与同次输入贯通；合成及 formal_clean 正式证据归 P0046 | layer.1 完整层真实权重集成入口，不新增数值 oracle | 工具/合成不替代正式证据接受；正式样本仅人工输入文本路径，未绑定视觉 bias，响应未实际覆盖最终 Inf 或正负零；不证明桶段、token→hash、真实激活/缓存轨迹、多层/完整模型、生产加载器或质量。layer.0 decoy 只验绑定隔离，完整专家表绑定不等于未选专家全部求值 |
| `ref/swa_block.py` | [SWA_BLOCK §1～§3](SWA_BLOCK.md#1-输入与结果)；实际 Attention/FFN 双子层组合、残差/pre 接缝与三个正式结果、联合快照及失败传播，证据与审议归 [P0044](../plan/p0044-swa-block-closure.md) | 同契约 layer.0 单 token 完整 Block 生产 scalar 的参照 | C++ 生产、完整模型维度真实权重 Block、真实激活/缓存轨迹、其他层及完整模型、Engram/压缩索引、长期缓存、GPU 等价与性能；小尺寸真实链和受控完整形状探针不替代完整权重求值，边界注入不证明全链可达 |
| `df::block::swa_block` | [SWA_BLOCK §4](SWA_BLOCK.md#4-c-生产接口与存储)，直接上一级为 `ref/swa_block.py`；固定模型公共消费、Attention/FFN 实际接线、联合预检及最终残差/当前 KV/下一 pre 统一提交，证据与审议归 P0044 生产阶段 | 同契约 layer.0 单 token 完整 Block 快路径 | 完整模型维度真实 checkpoint Block、真实激活/缓存轨迹、其他层及完整模型、Engram/压缩索引、长期缓存、GPU 等价与性能；工作树证据不替代已提交干净增量或最终人工验收 |
| `tools/ckpt_swa_block.py` 与 `df_swa_block_ckpt_exec` | [SWA_BLOCK §5](SWA_BLOCK.md#5-固定层绑定与验证路由)；同一 layers.0 Attention 与 FFN 全部材料联合绑定，同一人工输入贯穿新 Block，正式结果和新增接缝直接对照 Block 参照；合成与正式真实证据分别归 P0044 | 首层完整 Block 真实权重集成入口，不新增数值 oracle | 工具/合成通过不替代正式真实快照验收，内部 worktree 不替代 formal_clean；人工残差/pre/历史不是真实激活或缓存轨迹，不覆盖其他层、Engram/压缩索引、加载器或质量 |
| `df::attn::swa_sublayer` | [SWA_SUBLAYER §4](SWA_SUBLAYER.md#4-c-生产接口与存储)，直接上一级为 `ref/swa_sublayer.py`；完整模型公共消费、mHC/SWA 实际接线、子层联合预检及残差/当前 KV/下一 pre 统一提交，证据与审议归 P0043 生产阶段 | 同契约单 token 纯 SWA 子层快路径 | 真实完整子层 checkpoint、真实模型激活/缓存轨迹、长期缓存、压缩索引、完整 block/模型、GPU 等价与性能；工作树证据不替代已提交干净复现及人工验收 |
| `tools/ckpt_swa_sublayer.py` 与 `df_swa_sublayer_ckpt_exec` | [SWA_SUBLAYER §5](SWA_SUBLAYER.md#5-固定层绑定与验证路由)；固定 layers.0 注意力与 hc_attn/norm 原始绑定，三个正式结果与子层边界直接对照子层参照；合成绑定与真实快照证据分别归 P0043 | 固定层纯 SWA 子层真实权重集成入口，不新增数值 oracle | 工具/合成通过不替代真实快照验收；内部 worktree 不替代 formal_clean；人工残差/pre/历史不是真实激活或缓存轨迹，不覆盖其他层、压缩索引、加载器或模型质量 |
| `df::attn::swa_attention` | [SWA_ATTENTION §5](SWA_ATTENTION.md#5-c-生产接口与存储)，直接上一级为 `ref/swa_attention.py`；完整模型公共消费、真实分组/旋转/回写与窗口接线、联合预检及多结果提交；证据及审议归 P0042 生产阶段 | 同契约纯 SWA 单步快路径，当前逻辑 KV 可由调用方续接历史 | 同参照行除生产外的边界；工作树证据不替代已提交干净验收，生产入口不拥有长期缓存或证明调用方历史来源 |
| `tools/ckpt_swa_attention.py` 与 `df_swa_attention_ckpt_exec` | [SWA_ATTENTION §6](SWA_ATTENTION.md#6-固定层绑定与验证路由)；固定 layers.0 十三原始张量独立绑定，wo_a 生产反量化经完整参照对照，两个正式结果及全部组合边界对照已审参照；证据及审议归 P0042 | 固定层纯 SWA 真实权重集成入口，不新增数值 oracle | 工具和合成测试不替代真实快照验收，内部 worktree 阶段不替代 formal_clean；人工输入/历史不是真实激活或跨步缓存轨迹，不覆盖其他层、压缩索引、加载器或质量 |
| `df::attn::sparse_attention` | [SPARSE_ATTENTION §4](SPARSE_ATTENTION.md#4-生产接口工作区与失败)，直接上一级为 `ref/sparse_attention.py`；完整模型公共消费、同核心观测、稀疏读取与存储/环境保证，证据及审议归 P0041 | 同契约单 query 无状态稀疏注意力快路径 | 同参照行除 C++ 生产外的边界；局部结果不代替完整 attention，工作树验证不替代干净复现或人工验收 |
| `tools/ckpt_sparse_attention.py` 与 `df_sparse_attention_ckpt_exec` | [SPARSE_ATTENTION §5](SPARSE_ATTENTION.md#5-固定层-sink-绑定与知识路由)；固定 `layers.0.attn.attn_sink` 的独立绑定及完整数值阶段对照参照，证据及审议归 P0041 | 固定层 sink 真实权重集成验证入口，不新增 oracle | 工具/合成测试不代替真实快照验收；dirty 阶段报告不代替正式干净验收，人工 Q/KV 不是真实模型激活，不覆盖其他层及完整 K-A2 |
| `df::core::rope_qkv` / `rope_attention_inverse` | [ROPE §3～§4](ROPE.md#3-参照与生产接口)，上一级为 `ref/rope.py`；完整模型公共消费、同核心观测及存储/环境证据与审议归 P0040 | 同契约 RoPE 快路径及后续 attention 组合的位置组件 | 除 C++ 生产外同参照行；私有字节预检不等同于跨类型公共原地旋转，工作树验证不替代已提交干净复现或人工验收 |
| `df::core::bf16_grouped_linear` | [ATTENTION_PROJECTION §7～§8](ATTENTION_PROJECTION.md#71-独立分组收缩)，上一级为 `ref/bf16_grouped_linear.py`；生产存储/环境与参照对照证据归 P0039 | 同契约 BF16 分组快路径；输出投影生产组件 | 同分组参照行除生产入口外的边界；组件不代替组合及真实权重验收 |
| `df::core::attention_output_projection` | [ATTENTION_PROJECTION §8](ATTENTION_PROJECTION.md#82-c-生产接口与容量)，上一级为 `ref/attention_output_projection.py`；完整模型消费者、实际接线及联合存储/环境证据归 P0039 | 同契约单 token 输出投影快路径 | 同组合参照行除生产组合外的边界；完整模型受控权重不代替真实权重与激活；工作树验证不代替干净复现和人工验收 |
| `tools/ckpt_attention_output_projection.py` 与 `df_attention_output_projection_ckpt_exec` | [ATTENTION_PROJECTION §9](ATTENTION_PROJECTION.md#9-输出投影真实权重转换与验证路由)；固定四张量绑定、生产反量化对照既有参照后再执行完整组合，合成与真实证据分别归 P0039 | 固定层输出投影真实权重集成入口，不新增 oracle | 工具及合成验证不代替真实快照验收、其他层、真实模型激活、逆 RoPE、完整 attention/block 或生产加载器 |
| `df::quant::fp8_linear` | [COMPUTE §9.3](COMPUTE.md#93-c-接口存储与失败)，直接上一级为 `ref/fp8_linear.py`；生产矩阵、存储与环境证据归 [P0038](../plan/p0038-attention-projection-closure.md) | 同契约 FP8 单矩阵快路径；前投影生产组件 | 同矩阵参照行除生产矩阵外的边界；单矩阵不替代组合或真实权重验收 |
| `df::core::attention_projection` | [ATTENTION_PROJECTION §4](ATTENTION_PROJECTION.md#4-c-生产接口)，直接上一级为 `ref/attention_projection.py`；实际接线、联合存储与失败提交证据归 P0038 | 同契约单 token RoPE 前完整 Q/共享 KV 快路径 | 同组合参照行除生产组合外的边界；模型尺寸合成消费者不替代真实完整 Q/KV 验收 |
| `tools/ckpt_attention_projection.py` 与 `df_attention_projection_ckpt_exec` | [ATTENTION_PROJECTION §5](ATTENTION_PROJECTION.md#5-真实权重绑定与验证路由)；固定 `layers.0.attn` 投影及 norm 八张量绑定，直接对照组合参照；合成与真实证据分别归 P0038 | 固定层前投影真实权重集成验证入口，不新增 oracle | 工具/合成测试不替代真实快照验收；其他层、真实模型激活、RoPE/cache、生产加载器与模型质量 |
| `df_quant` FP8 块缩放单输出点积 | [COMPUTE §8.5](COMPUTE.md#85-生产-c-scalar)，上一级为 `ref/fp8_compute.py`，实施与验收证据归 [P0028](../plan/p0028-fp8-grouped-dot-scalar.md) | 同契约 FP8 单输出计算快路径 | 同 `ref/fp8_compute.py` 行；生产激活量化与二维选行的测试组合不验收完整线性层或共享专家 |
| `df_quant` 专家分组点积 | [COMPUTE §6](COMPUTE.md#6-生产-c-scalarsrcquant) | 同契约计算快路径 | 同 `ref/compute.py` 行 |
| `ref/act_quant.py` | [ACTQUANT](ACTQUANT.md) | 同契约生产激活量化 scalar | K-X1 kernel（须经生产 scalar）、inplace/KV 量化、`fp4_act_quant`、权重量化、K-E1/K-E2、完整专家 MLP |
| `ref/fp4_act_quant.py` | [FP4_ACTQUANT §1～§3](FP4_ACTQUANT.md)；固定双配置单行 BF16→packed E2M1/scale、独立阶段位与既有反量化 BF16 重建组合，证据与审议归 [P0048](../plan/p0048-fp4-kv-index-quant-closure.md) | 同契约 FP4 动态量化生产 scalar 的参照 | C++ 生产、官方 GPU parity、真实激活、缓存/Compressor/Indexer 接线或完整模型；全部合法 BF16 amax/有符号端点及大 scale 锚点不等于全部混合组穷举，重建为全部可生成 scale 的代表行及定向边界；MXCSR 仅新增量化参照普通/trace/拒绝，不外推既有重建组合的环境保证 |
| `df_quant` 单行激活量化 | [ACTQUANT §7](ACTQUANT.md#7-生产-c-scalarsrcquant) | 同契约激活量化快路径 | `ref/act_quant.py` 行除 K-X1 kernel 外的边界同样适用；单行入口不单独验收完整线性层 |
| `df::quant::fp4_act_quant` | [FP4_ACTQUANT §4](FP4_ACTQUANT.md#4-c-接口与失败保证)，直接上一级为 `ref/fp4_act_quant.py`；固定双配置量化、私有共核心阶段观测及既有 BF16 反量化组合，生产证据与审议归 P0048 | 同契约 FP4 动态量化快路径 | 工作树不替代已提交干净验收；合法 BF16 amax/有符号端点与大 scale 锚点全码对照不是混合组全组合穷举；重建为全部可生成 scale 代表行及定向边界。别名/防读为代表类，成功分配探针只拦截 new/new[]；K=4096 消费样本不是静态栈界证明。MXCSR 两配置仅 uniform 行成功及代表拒绝，不外推重建组合；真实激活、缓存、Compressor/Indexer、GPU 及完整模型边界同参照行 |
| `ref/expert.py` | [EXPERT §1～§4](EXPERT.md#1-接口与输入)；复用激活量化、逐行点积并独立验证非线性 | 同契约生产 SwiGLU bridge 与单 token FP4 专家生产实现 | batch、路由选择/多专家聚合、共享专家、生产加载器、真实完整三矩阵与真实模型激活、模型质量；合成逐阶段验证不替代这些证据 |
| `ref/shared_expert.py` | [EXPERT §7](EXPERT.md#7-单-token-fp8-共享专家)；复用既有量化、FP8 单输出点积和无权重桥，证据归 [P0029](../plan/p0029-shared-expert-oracle.md) | 同契约单 token FP8 共享专家生产实现的参照 | 生产共享专家、通用 FP8 linear/矩阵 API、routed/shared 合流及最终 MoE 转换、注意力投影、真实 checkpoint/模型激活、生产加载器、batch、官方 GPU 等价与模型质量 |
| `df_quant` FP8 共享专家 | [EXPERT §7.3](EXPERT.md#73-生产-cpu-scalar)，上一级为 `ref/shared_expert.py::shared_expert/trace_shared_expert`，实施与验收证据归 [P0030](../plan/p0030-shared-expert-scalar.md) | 同契约单 token FP8 共享专家快路径 | 同 `ref/shared_expert.py` 行除生产共享专家外的边界；合成逐阶段生产组合不替代真实共享权重三矩阵、完整 MoE 或上游组件验收 |
| `df_quant` SwiGLU bridge | [EXPERT §5](EXPERT.md#5-生产-swiglu-bridge)；上一级为 `ref/expert.py::swiglu` 及独立区间边界期望 | 同契约完整专家生产实现的非线性桥 | W1/W3 双投影、共享输入量化、第二次激活量化、W2、完整专家统一失败原子性、路由权重生成、多专家/共享专家、SIMD/CUDA 与融合 |
| `df_quant` 专家线性层 | [COMPUTE §7](COMPUTE.md#7-单-token-专家线性层)；上一级为 Python 激活量化与逐行点积参照组合 | 同契约单 token 完整线性快路径 | batch、非线性与专家串接、路由和共享专家、K-E1/K-E2；不能由组件已验收替代矩阵级验收 |
| `df_quant` 完整 FP4 专家 | [EXPERT §6](EXPERT.md#6-生产完整专家)；上一级为 `ref/expert.py::expert/trace_expert`，证据归 [P0022](../plan/p0022-expert-scalar.md) | 同契约单 token 单专家快路径 | router/权重生成、多专家聚合、共享 FP8 专家、batch、生产加载器、真实模型激活和质量 |
| `ref/router.py` | [ROUTER](ROUTER.md)；官方 Gate 阶段与 D0018 的 CPU 选择，证据归 [P0023](../plan/p0023-router-oracle.md) | 同契约生产单 token 主干 router；合成接口测试将编号及 FP32 权重交给既有专家 | 不能替代生产 router 验收；真实 Gate 权重/模型激活、共享 FP8 专家、多专家聚合及完整 MoE、DSpark 配置、batch；确定性 tie 与 CPU 归约不证明官方 GPU 等价 |
| `df_core` 主干 router | [ROUTER §6](ROUTER.md#6-生产-cpu-scalar)，上一级为 `ref/router.py::route/trace_route`，证据归 [P0024](../plan/p0024-router-scalar.md) | 同契约单 token 主干路由快路径；合成编号/权重直接衔接既有生产专家 | 真实 Gate 权重/模型激活、共享 FP8 专家、多专家聚合及完整 MoE、DSpark 配置、batch、官方 GPU 等价或模型质量；单专家衔接不替代聚合验收 |
| `ref/moe.py` | [MOE](MOE.md)，上游复用既有路由与专家参照，证据归 [P0025](../plan/p0025-routed-branch-oracle.md) | 同契约单 token 主干 routed 分支生产聚合；按编号累加的 FP32 部分和 | 参照通过不替代生产聚合的独立实现验收；共享 FP8 专家及完整 MoE 的最终转换、真实 Gate/专家权重加载及模型激活、DSpark、batch、调度/多卡归约；组件组合不替代上游或端到端验收 |
| `df_core` routed 分支 | [MOE §5](MOE.md#5-生产-cpu-scalar)，上一级为 `ref/moe.py::routed/trace_routed`，实施与验收证据归 [P0026](../plan/p0026-routed-branch-scalar.md) | 同契约单 token routed 分支快路径；保留共享支路接入前的 FP32 部分和 | 同 `ref/moe.py` 行；新增生产组合入口不替代上游算术、真实权重或完整 MoE 验收 |
| `ref/full_moe.py` | [MOE §6](MOE.md#6-单-token-完整-moe-参照)；复用两支路参照，独立验证合流与最终 BF16，实施与验收证据归 [P0031](../plan/p0031-full-moe-oracle.md) | 同契约单 token、单进程主干完整 MoE 生产实现 | 生产合流、真实 Gate/两类专家 checkpoint 与模型激活、加载器、Transformer block/完整模型、DSpark、batch、调度/多卡归约；合成组合不替代上游组件或端到端验收 |
| `df_core` 完整 MoE | [MOE §7](MOE.md#7-完整-moe-生产-cpu-scalar)，直接上一级为 `ref/full_moe.py::moe/trace_moe`；合成文本/图像两支路、合流及最终 BF16、联合存储/失败与环境证据归 [P0032](../plan/p0032-full-moe-scalar.md) | 同契约单 token、单进程主干完整 MoE 快路径 | 同 `ref/full_moe.py` 行除生产合流外的边界；新增组合不替代上游算术、真实权重或端到端验收，不证明工作区复用优化或性能提升 |
| `ref/mhc.py` | [MHC](MHC.md) 的单 token RMSNorm、mHC 基础运算与 Single-Pass 接线契约；证据归 [P0035](../plan/p0035-mhc-rmsnorm-oracle.md) | 同契约 mHC/RMSNorm 生产 scalar；测试侧受控子层核对初始及跨层系数传递 | C++ 生产实现、真实 checkpoint/模型激活、实际 attention/MoE 集成、完整 Transformer block/模型、通用张量 API；受控接线不替代真实子层，有限域 CPU 选择不证明官方异常传播 |
| `df_core` mHC/RMSNorm | [MHC §6](MHC.md#6-生产-c-scalar)，直接上一级为 `ref/mhc.py` 五个普通及 trace 入口；逐阶段编码、生产存储/环境与测试侧受控接线证据归 [P0036](../plan/p0036-mhc-rmsnorm-scalar.md) | 同契约单 token mHC/RMSNorm 快路径及后续真实子层装配的生产基础 | 同 `ref/mhc.py` 行除 C++ 生产实现外的边界；受控接线不替代真实 attention/MoE 或完整层验收，未证明性能提升 |
| `ref/ffn.py` | [FFN §1～§3](FFN.md#1-输入与结果)；复用 mHC/RMSNorm 与完整 MoE 普通入口，新增组合边界、独立接线期望与参数联合快照，证据及验收状态归 [P0037](../plan/p0037-ffn-sublayer-closure.md) | 同契约单 token FFN 子层生产 scalar | 生产子层、真实 hc/norm 与完整子层 checkpoint 组合、真实模型激活、attention/完整 block/模型、batch、多层、生产加载器与模型质量；测试侧错误接线及边界注入不替代生产或上游算术验收 |
| `df_core` FFN 子层 | [FFN §4](FFN.md#4-c-生产接口)，直接上一级为 `ref/ffn.py::ffn/trace_ffn`；实际组件接线、联合存储/失败与环境验证归 [P0037](../plan/p0037-ffn-sublayer-closure.md) 生产阶段 | 同契约单 token FFN 子层快路径 | 真实完整子层 checkpoint、真实模型激活、attention/完整 block/模型、batch、多层、生产加载器、官方 GPU 等价与模型质量；工作树验证不替代干净复现与人工验收 |
| `tools/ckpt_ffn.py` 与测试专用 `df_ffn_ckpt_exec` | [FFN §5](FFN.md#5-验证与知识路由)；固定 `layers.0` 的 hc/norm、Gate、完整专家表与共享矩阵绑定，直接对照 `ref/ffn.py`；合成绑定与真实快照证据分别归 P0037 | 固定层 FFN 真实权重集成验证入口，不新增数值 oracle | 工具和合成测试不替代真实快照验收；真实模型激活、模型质量、生产加载器、其他层及未选专家数值等价 |
| `tools/ckpt_inventory.py` | 本页 §2.1～§2.2 的 [ckpt] 事实；运行方法见 [BUILD §7](BUILD.md#7-测试清单) | 未来 `src/artifact` 读取器的张量清单 | 码点统计以外的数值语义、pack 格式与转换、读取性能、其他快照 |
| `tools/ckpt_expert.py` | §2.1 路由专家行布局与既有 ACTQUANT/COMPUTE 契约；读取和运行约束见 [BUILD §7](BUILD.md#7-测试清单) | 真实权重选定行的集成验证入口，不新增数值 oracle；读取由独立合成字节验收，计算对照既有 Python 参照组合 | 未选权重载荷、真实模型激活、完整线性层/专家 MLP、生产 artifact 读取器；人工输入的局部 parity 不证明模型质量 |
| `tools/ckpt_linear.py` | §2.1 路由专家布局与 [COMPUTE §7](COMPUTE.md#7-单-token-专家线性层)；读取和运行约束见 [BUILD §7](BUILD.md#7-测试清单) | 固定专家完整 w1 的集成验证入口，不新增数值 oracle；独立验收读取字节，全输出对照 Python 参照组合 | 未选矩阵、真实模型激活、完整专家 MLP、生产 artifact 读取器；人工输入 parity 不证明模型质量 |
| `tools/ckpt_expert_mlp.py` | §2.1 路由专家布局与 [EXPERT §6](EXPERT.md#6-生产完整专家)；读取和运行约束见 [BUILD §7](BUILD.md#7-测试清单) | 固定专家完整 w1/w3/w2 的集成验证入口；读取由独立合成字节核对，生产完整调用逐阶段对照既有专家 oracle | 其他专家载荷、真实模型激活、MoE 聚合、生产 artifact 读取器和模型质量；不新增数值 oracle |
| `tools/ckpt_shared_expert.py` | §2.1 共享专家布局与 [EXPERT §7](EXPERT.md#7-单-token-fp8-共享专家)；运行见 [BUILD §7](BUILD.md#7-测试清单)，证据归 [P0033](../plan/p0033-checkpoint-shared-expert.md) | 固定 `layers.0.ffn.shared_experts` 完整 w1/w3/w2 的集成验证入口；独立核对读取字节与块 scale 配对，普通/观测生产调用逐阶段对照既有共享专家参照 | 其他层载荷、gate/路由与完整 MoE checkpoint、真实模型激活、生产加载器与模型质量；不新增数值 oracle |
| `tools/ckpt_full_moe.py` 与测试专用 `df_full_moe_ckpt_exec` | §2.1 路由专家与共享专家布局、[ROUTER](ROUTER.md)、[EXPERT §6/§7](EXPERT.md#6-生产完整专家)、[MOE §6～§7](MOE.md#6-单-token-完整-moe-参照)；运行见 [BUILD §7](BUILD.md#7-测试清单)，证据归 [P0034](../plan/p0034-checkpoint-full-moe.md) | 固定 `layers.0.ffn` 真实 Gate、完整真实专家表（只读映射，测试专用执行器）与实际所选专家三矩阵接入生产 `full_moe` 的集成入口；独立核对全部 N 绑定与载荷指纹、直接对照完整 N 的 `ref/full_moe`，普通/观测逐边界比较 | 其他层载荷、未选专家的数值等价、真实模型激活、生产加载器/artifact、Transformer block/完整模型、batch、调度/多卡、官方 GPU 等价与模型质量；不新增数值 oracle |

全部条目均不覆盖 SIMD/CUDA、官方 GPU 逐位等价、checkpoint 转换、K-E1 质量偏差与端到端一致；验证环境限 [BUILD §1](BUILD.md#1-支持环境) 的 ENV-A。

W4A16 decode 默认规划不变。实现 parity 与相对官方 FP8 dynamic 路径的质量偏差分别验收；后者须从共同量化前激活覆盖动态量化链并记录环境，不能以路径差异本身代替质量测量。双 arch 顶层锁仍按冻结 prompt 集独立验收 sm80/sm120 端到端贪心逐 token 一致，不由局部 oracle 保证。

§2.9 三项 **[R]** 特性无参考实现，其验证只能靠质量门禁三件套（困惑度 / needle / 贪心 parity）+ 官方 API 输出对照。Engram 三表（token_map/multipliers/primes）与官方逐位一致是 §2.6 不变量的硬要求。


## 5. 采样建议（官方）

temperature 1.0，top_p 0.95 或 1.0，max_tokens ≥ 256K。[卡] chat_template.jinja（15KB）在 repo 根目录 [代码]。

## 6. 官方推理栈（已收编：`third_party/reference/`）

repo 自带最小推理栈 `inference/`（torch≥2.10、tilelang==0.1.8；无 HF transformers 建模文件）；其中 `engram.py` 为 Engram 编码/哈希官方实现（§2.6）。`encoding/` 为**聊天编码**官方实现（chat 模板、DSML 工具调用、思维链与 reasoning effort、图像占位；含 5 组输入/期望输出测试）。来源、commit 与维护规则见 `third_party/reference/PROVENANCE.md`（只读镜像，分析结论写入 docs/ 不写回）。

