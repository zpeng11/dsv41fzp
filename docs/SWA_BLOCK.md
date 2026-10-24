# SWA_BLOCK — 显式窗口快照上的 layer.0 单 token 完整 Block 契约

本页是 [P0044](../plan/p0044-swa-block-closure.md) 的唯一新增组合契约，选择理由及审议状态见 [D0036](../plan/decisions/d0036-swa-block-composition.md)，实施与验收状态只归 P/STATUS。**[官方]** 指只读镜像 `third_party/reference/inference/model.py:976–994,1159–1163,1259–1268` 的双半层接线与 pre 传递；**[组合]** 为本项目 CPU 组合约束，**[生产]** 为 C++ 存储与环境约束。模型常量、层差异及格式只引用 [MODEL §1、§2](MODEL.md#1-概览)，环境限 [BUILD §1](BUILD.md#1-支持环境) ENV-A；下述尺寸是接口规格，不是性能测量。既有算术和内部失败域分别引用 [SWA_SUBLAYER](SWA_SUBLAYER.md)、[FFN](FFN.md)，不在本页重述，也不由 CPU 组合推定官方 GPU 等价。

## 1. 输入与结果

H、D、L、I、E 分别取 MODEL 的主干残差副本数、隐藏维度、head_dim、专家中间维度与路由专家数。公开入口只处理单 token、单进程、完整模型形状的 layer.0 纯 SWA Block，不接收层号、形状配置、压缩分支或缓存管理器。[组合]

| 材料 | 布局与语义 |
| --- | --- |
| `residual_bf16` | H*D 个有限 BF16 原始位，按 `[H,D]` 行连续展开 |
| `incoming_pre_bits` | H 个有限 FP32 原始位，由调用方提供，不强制 one-hot、正值或归一化 |
| `position`、`history_bf16` | 完整继承 SWA_SUBLAYER 的位置、精确历史长度、时间序和来源前提 |
| Attention 参数组 | 该层 attn hc/norm 与完整纯 SWA 参数，沿用 SWA_SUBLAYER；hc.dim 必须为 D |
| FFN 参数组 | 该层 ffn hc/norm、Gate/bias、完整专家表、共享矩阵及 image_token/可选 bias_vl，沿用 FFN；hc.dim、Gate 与两类专家的隐藏维度必须为 D，专家中间维度为 I，完整表含 E 项 |
| `output_bf16` | H*D 个 BF16，FFN 子层完成后的最终残差 |
| `next_pre_bits` | H 个 FP32，来自 FFN，供下一子层消费 |
| `current_kv_bf16` | L 个 BF16，Attention 实际消费的已旋转、量化回写后的当前行 |

两个参数组的维度及全部跨组件关系在求值前验证；同形状不能证明权重属于同层，真实层身份由 §5 的绑定负责。调用方按 [MHC §4](MHC.md#4-single-pass-接线与观测) 提供首层初始 pre，本入口不注入默认值、不裁剪或重算 pre。image_token/bias_vl 只透传至 FFN，保留既有选择与验证语义，不承担图像处理。[官方][组合]

输入材料在整个调用期间保持稳定。历史仍是调用方提供的同层、同参数、对应位置的逻辑快照，本入口检查形状与编码，不证明来源或重算历史。三个正式结果共同成功交付；调用方只在 Block 成功后按 SWA 子层约定更新下一步历史。本入口不修改历史、不持有跨调用状态。[组合]

## 2. 接线与数值域

所有阶段消费同次实际结果：[官方][组合]

```text
attention = swa_sublayer(residual, incoming_pre, position, history,
                         attention_params)
ffn       = ffn_sublayer(attention.output, attention.next_pre, ffn_params)
return ffn.output, ffn.next_pre, attention.current_kv
```

FFN 的 hc_mixes、折叠、归一化与残差回写均基于 Attention 更新后的残差；其折叠系数只使用 Attention 产生的 next_pre，不使用 Block incoming_pre，也不回灌 FFN 自己产生的 pre。保留子层正式 BF16/FP32 边界，不走高精度旁路、不另加残差或重算 KV。[官方][组合]

| 接缝 | 行为 |
| --- | --- |
| 外部残差/pre 与两个参数组 | 求值前按各子层有限域及本页形状关系完整预检 |
| Attention 内部 | 完整继承 SWA_SUBLAYER，不改变当前行、旋转、窗口、舍入或子层失败域 |
| Attention 残差进入 FFN | 按 FFN 有限输入域检查；Attention 合法产生的 BF16 Inf 在这里成为 Block 中间运行失败 |
| Attention pre 进入 FFN | 按 FFN 既有 pre 输入规则消费，不重算、重排或归一化 |
| FFN 内部及最终残差 | 完整继承 FFN；最终残差可合法为 BF16 Inf，不再增加下游有限性筛选，成功不含 NaN |
| 成功 next_pre/current_kv | 分别继承 FFN/SWA_SUBLAYER 的有限成功域 |

子层成功不保证 Block 成功。中间域拒绝不追溯成外部参数错误，不钳位、不回退或改变旧子层输出域。认证耗尽和其他适用上游异常原样传播；Attention 已成功时若 FFN 拒绝或运行失败，残差、KV、pre 和全部 Block 观测均不作为正式结果交付。[组合]

## 3. Python 参照与观测

`ref/swa_block.py` 定义冻结参数记录与普通/trace 同参数入口。参数记录只组织已有材料，不引入新矩阵格式：[组合]

- `SwaBlockAttentionParams` 含 `hc_params`、`norm_weight_bf16` 以及 SWA_SUBLAYER 的 `wq_a`、`q_norm_weight_bf16`、`wq_b`、`wkv`、`kv_norm_weight_bf16`、`wo_a`、`wo_b`、`sink_bits`。
- `SwaBlockFfnParams` 含 `hc_params`、`norm_weight_bf16` 以及 FFN 的 `gate`、`bias_bits`、`experts`、`shared_w1`、`shared_w2`、`shared_w3`、`image_token=False`、`bias_vl_bits=None`。
- `SwaBlockParams` 含 `attention: SwaBlockAttentionParams` 与 `ffn: SwaBlockFfnParams`；HcParams、各矩阵及专家项类型完全沿用原入口。冻结外层记录不等于其借用序列已冻结，调用仍必须完成下述入口快照。

```text
swa_block(residual_bf16, incoming_pre_bits, position, history_bf16,
          params: SwaBlockParams) -> SwaBlockOutput
trace_swa_block(...) -> SwaBlockTrace
```

不可变 `SwaBlockOutput` 含原始位 tuple `output_bf16`、`next_pre_bits`、`current_kv_bf16`。不可变 `SwaBlockTrace` 含 `output` 和下表同次接缝，不重复正式结果、不聚合两个子层的完整 trace：[组合]

| 观测字段 | 编码与长度 |
| --- | --- |
| `attention_residual_bf16` | BF16，H*D，实际送入 FFN 的 Attention 正式残差 |
| `attention_pre_bits` | FP32，H，实际送入 FFN 的 Attention next_pre |

普通/trace 共核心，均调用两个实际子层；只在成功时保留新增 Block 接缝，不调用子层 trace 或重建其内部边界。输入为一维、长度精确的原始位序列；编码与 position 仅收非 bool 整数，image_token 沿用 FFN 的 bool 规则，不隐式 flatten、广播、截断或转换 dtype。[组合]

先核对全部元数据、类型与跨子层形状，再对所有外部材料取得不可变快照并完整校验，包括全部 Attention 载荷、未选专家与未选 bias_vl；之后才求值。不能仅先调用 Attention、再由 FFN 首次检查其外部参数。可复用既有私有参数检查，缺少参数专用检查时只在新 Block 模块补必要检查；不构造占位残差/normalized、不提前执行任一子层来检查后段材料，不修改旧 oracle。求值时允许两个公开子层再次检查已经快照的参数和实际生成的中间输入。[组合]

类型错误为 TypeError，形状、长度、位置、编码及数值域失败为 ValueError，认证耗尽为 ArithmeticError，其他适用异常沿上游。输入不变，失败不返回部分结果或 trace；不保证并发修改或自定义序列主动改变其他对象时的一致性。环境保证取两子层共同边界：硬件异常须屏蔽；结果不依赖舍入及 FTZ/DAZ，控制位不变、已有 sticky 不清除，允许上游私有 Decimal 新增 sticky；调用方 Decimal context 不被污染，不承诺完整 MXCSR 不变。[组合]

## 4. C++ 生产接口与存储

公共头 `include/df/block/swa_block.h`，实现归 `src/block` 的 `df_block` 静态库，命名空间 `df::block`。库消费 df_attn/df_core/df_quant，不引入 core/attn 到 block 的反向依赖；消费者只包含公共头并链接生产库。构建沿用 baseline/strict FP/sanitize 目标约束；正常与既有 core scope 构建，quant-only 不构建，不增加新的 scope。BF16/FP32 分别以 uint16_t/uint32_t 原始位表示：[生产]

```cpp
struct SwaBlockParams {
  df::attn::SwaSublayerParams attention;
  df::core::FfnParams ffn;
};

std::array<std::uint32_t, df::core::kMhcCopies> swa_block(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre,
    std::uint32_t position, std::span<const std::uint16_t> history,
    SwaBlockParams params, SwaBlockWorkspace work,
    std::span<std::uint16_t> out,
    std::span<std::uint16_t> current_kv_out);
```

描述符按值传递、非拥有。只读载荷长度精确；out/current_kv_out 至少 H*D/L 个 BF16，允许多余容量但尾部不写。next_pre 由定长数组按值返回，不另设系数输出 span。[生产]

### 4.1 工作区与提交位置

`SwaBlockWorkspace` 的全部变长存储由调用方提供：[生产]

| 字段 | 类型与有效容量 |
| --- | --- |
| `attention` | SwaSublayerWorkspace，完整继承 SWA_SUBLAYER §4.1，按 position 确定窗口容量 |
| `ffn` | FfnWorkspace，完整继承 FFN §4，维度为模型 D/I/E |
| `attention_residual_bf16` | BF16 span，H*D，接收 Attention 的正式残差并作为 FFN 输入 |
| `current_kv_bf16` | BF16 span，L，接收 Attention 的正式当前行，直到 Block 成功前不交付 |

全部嵌套工作区写前缀及两个 Block 暂存彼此分离，不按阶段生命周期复用。两个 Block 暂存必须与 Attention 子层内部暂存及所有其他写区分离，不能把子层内部工作区同时作为其正式输出。只向子层传有效前缀，不把多余工作区容量扩成下游输出保护范围。Attention next_pre 使用有界私有定长存储，普通/观测均消费同次实际系数。[生产]

最终直接调用 FFN 写正式 out，复用其成功后提交保证，不另设最终残差副本；其返回后只允许执行已完整预检且不会失败的 current_kv/观测复制及 FFN next_pre 按值返回。所有可失败检查、分配和数值求值必须位于正式 out 首次写入之前。Attention 已写入 Block 暂存不算正式交付。[生产]

### 4.2 联合预检与失败

入口按值快照描述符，借用载荷及完整专家描述符表在调用期间稳定有效，不复制整套权重。先验证全部元数据、固定形状、两个 hc.dim、位置/历史关系、容量、计数乘法、字节数、地址范围和存储分离，再完整检查全部外部编码，最后才数值求值或写入调用方存储。允许局部提取/复用必要生产私有预检，不改变旧公开行为；尚未生成的 Attention 残差/pre 不参与外部参数预检，生成后按 §2 检查，不用占位数据执行下游。[生产]

有效工作区写前缀覆盖两个子层及两个 Block 暂存，彼此分离，并与全部外部只读材料及完整正式输出/观测 span 分离。out、current_kv_out 和各观测 span 的完整范围互不重叠，其有效写前缀与全部只读材料分离；只读区可共享、精确相邻合法。工作区未使用尾部不计为该角色的写范围，正式输出/观测的完整范围保护各自尾部。不支持原地改历史、结果覆盖输入或跨子层别名。[生产]

外部拒绝为 std::invalid_argument，全部调用方存储不变。中间域失败与其他认证/定宽异常沿上游传播；中间非有限拒绝即使同为 std::invalid_argument，也属于运行失败。运行失败仅有效工作区可变，只读材料、两个正式输出及全部观测的完整范围保持不变，next_pre 不返回。§4.1 的统一提交只保证异常可见性，不承诺并发观察下的事务原子性。[生产]

### 4.3 观测、资源与环境

私有 `df::block::detail::trace_swa_block` 与普通入口共核心，保留相同正式输出和返回值，另按值接收观测描述符。字段、类型与有效长度逐项对应 §3，观测 span 可有多余容量，仅成功后从同次 Block 暂存或定长系数复制有效前缀，纳入 §4.2 联合预检；不调用子层 trace，不重复正式结果。[生产]

成功数值路径无动态分配，私有自动存储有界，不随 D/I/E、历史或位置增长，无递归或变长自动数组；异常对象的运行库分配不在保证内。普通/观测在外部拒绝、运行失败和成功下均保持完整 MXCSR，结果不依赖舍入及 FTZ/DAZ，调用要求硬件异常屏蔽。这是 Block 新入口的独立验收义务，不从两个子层直接外推，也不外推给 Python。[生产]

## 5. 固定层绑定与验证路由

`tools/ckpt_swa_block.py` 与测试专用 `df_swa_block_ckpt_exec` 固定同一快照的 layers.0，联合复用 SWA_SUBLAYER §5 与 FFN §5 的读取、只读映射、转换及完整专家表模式。两组 hc/norm、Attention 全部材料、FFN Gate/bias、全部专家及共享矩阵逐项按实际名称、dtype/shape、字节长度与读取区间验证；不新增权重格式、生产加载器或 pack。wo_a 等转换保留本次原始/转换载荷身份与校验，不使用无身份旧转换文件，不把运行时 dtype 当作磁盘存储 dtype。[组合]

同一组可复现人工有限残差、非默认 pre、position/history 实际贯穿新 Block，FFN 路由与结果来自 Attention 的实际输出。一次新 Block 参照供生产普通/观测及多执行器复用，比较三个正式结果与 §3 全部新增边界；有限值、零符号及合法最终 Inf 按位，成功不含 NaN，不新增 NaN 分类例外。两份旧半层报告、旧输入对应的专家选择或旧输出不能充当整层真值。[组合]

报告保存快照、源码/执行器身份、共享输入与历史/pre、两组原始/转换载荷指纹、实际 dtype、读取/映射边界、逐字段比较、退出状态与 stdout/stderr；缺材料或执行器故障非零退出、不 skip。人工输入和历史不证明真实模型激活或跨步缓存轨迹。[组合]

参照的独立期望只核对新增接缝，不导入被测 Block 包装或重验旧算术。小尺寸真实组件链仅由私有形状入口复用同一组合核心，尺寸同时满足两子层约束，不扩大公开形状域；替代组件的完整模型形状受控探针只证明形状与接线，不称数值 parity，也不能代替完整模型维度的真实组合。增量、错误检出及最终证据只记 P0044；实际交付后依 D0011 向 MODEL §4 登记覆盖、BUILD §7 登记运行入口，本页不记录评审过程或运行计数。[组合]
