# LAYER1_BLOCK — 显式材料上的 layer.1 单 token 完整层契约

本页是 [P0046](../plan/p0046-layer1-block-closure.md) 的唯一新增组合契约，选择理由及审议状态见 [D0038](../plan/decisions/d0038-layer1-block-composition.md)，实施与验收状态只归 P/STATUS。**[官方]** 指只读镜像 `third_party/reference/inference/model.py:976–994,1261–1267` 的 Engram 前缀与 Block 接线；**[组合]**、**[生产]** 分别为本项目 CPU 组合规则及 C++ 存储约束。模型常量与层差异只引用 [MODEL §1、§2](MODEL.md#1-概览)，环境限 [BUILD §1](BUILD.md#1-支持环境) ENV-A；接口尺寸不是性能测量，不推定官方 GPU 等价。

## 1. 输入、接线与结果

公开入口固定 layer.1、单 token、单进程、完整模型形状的文本路径。H、D、L 沿用 MODEL 的残差副本数、隐藏维度和 head_dim；材料如下：[组合]

- 外部残差、incoming pre、position/history 及三个结果的布局、长度与值域沿用 [SWA_BLOCK §1](SWA_BLOCK.md#1-输入与结果)。这里的 pre 来自调用方提供的上一层 FFN，不注入首层默认值；历史为同一 layer.1、同参数与对应位置的逻辑快照，入口不证明来源、不修改历史。
- Engram 参数完整沿用 [ENGRAM §1](ENGRAM.md#1-材料与责任边界) 的有序行号、原始行/scale、wkv 与 q/k；行号仅作预检/绑定元数据，不驱动取行。
- Attention/FFN 参数复用 SWA_BLOCK §3 的记录类型，但材料须属于 layer.1。新入口另验证本页层契约，不将旧 layer.0 入口扩为任意层，也不从同形状推定层身份；真实层身份由 §4 绑定。
- 聚合参数中的 FFN `image_token` 必须为 false；Python 仍按旧规则只收 bool。提供的可选视觉 bias 仍完整验证，但不选择。入口无 token_mask、不把 FFN 标志当作 Engram mask，不承担多模态语义。

所有阶段消费同次实际结果；下式 `pure_swa_core` 表示复用既有纯 SWA 数值核心，并非扩大旧 layer.0 公开入口的语义：[官方][组合]

```text
engram_residual = engram_consume(residual, engram_params)
require_finite(engram_residual)
result = pure_swa_core(engram_residual, incoming_pre, position, history,
                       block_params)
return result.output_bf16, result.next_pre_bits, result.current_kv_bf16
```

Engram 不生成、修改或重算 incoming pre；Attention 的混合与折叠均基于 Engram 正式 BF16 输出，后续残差/pre 传递完全继承 [SWA_BLOCK §2](SWA_BLOCK.md#2-接线与数值域)。不增加高精度旁路、额外残差或 KV 重算。[官方][组合]

Engram 内部域继承 [ENGRAM §2](ENGRAM.md#2-新增数值接缝)。其合法 BF16 Inf 输出在进入纯 SWA 核心前成为整层中间运行失败，不追溯为外部输入错误、不钳位或回退；Attention→FFN 与最终输出域继续继承 SWA_BLOCK §2，最终残差不再增加有限性筛选。Engram 成功不是整层成功，只有后段全部成功才交付最终残差、FFN next_pre、Attention 当前 KV 和全部观测；调用方此后才可更新历史。[组合]

## 2. Python 参照与最小观测

`ref/layer1_block.py` 定义冻结 `Layer1BlockParams(engram: EngramParams, block: SwaBlockParams)`；不新增矩阵或专家格式。正式结果复用 SWA_BLOCK §3 的不可变 `SwaBlockOutput` 记录类型：[组合]

```text
layer1_block(residual_bf16, incoming_pre_bits, position, history_bf16,
             params: Layer1BlockParams) -> SwaBlockOutput
trace_layer1_block(...) -> Layer1BlockTrace
```

普通/trace 共核心，实际复用既有 Engram 与纯 SWA 核心。`Layer1BlockTrace` 含 `output`、新增 `engram_residual_bf16`（H*D 个 BF16 原始位 tuple）及 SWA_BLOCK §3 已定义的 `attention_residual_bf16`、`attention_pre_bits`；字段都来自同次求值，仅成功返回，不重复正式结果、不聚合 Engram/Attention/FFN 完整 trace。允许复用 Block 的两字段组合观测，不重建上游内部轨迹。[组合]

联合预检先核对全部元数据、类型和跨组件形状，再取得全部外部材料的不可变快照并完整验证内容，包含未选专家和未选视觉 bias，之后才求值。参数形状须同时满足 Engram 与纯 SWA/FFN 约束，不构造占位残差或执行下游来检查参数。尚未生成的 Engram 残差不读内容；快照中的原始残差不能替代实际 Engram 输出。可复用旧私有检查，缺少参数专用检查时仅在新模块补必要检查，不修改旧 oracle、不复制算术；求值时允许旧组件再次检查已快照的材料。[组合]

输入类型、整数/长度规则及异常类别分别继承 [ENGRAM §3](ENGRAM.md#3-python-参照与观测)、[SWA_BLOCK §3](SWA_BLOCK.md#3-python-参照与观测)，新文本标志约束按外部值域拒绝。输入不变，失败不返回部分结果或 trace。环境保证取两者共同边界，不把 Engram 的局部环境处理扩成整层策略，不承诺 Python 完整 MXCSR 不变。私有小尺寸入口复用同一核心，形状取所有组件约束交集，不扩大公开形状域。[组合]

## 3. C++ 生产接口与整层提交

公共头 `include/df/block/layer1_block.h`，实现归 `src/block` 的 df_block，依赖方向及构建/sanitizer scope 沿用 [SWA_BLOCK §4](SWA_BLOCK.md#4-c-生产接口与存储)。参数与工作区仅聚合既有非拥有描述符：[生产]

```cpp
struct Layer1BlockParams {
  df::attn::EngramParams engram;
  SwaBlockParams block;
};
struct Layer1BlockWorkspace {
  df::attn::EngramWorkspace engram;
  SwaBlockWorkspace block;
  std::span<std::uint16_t> engram_residual_bf16;
};
std::array<std::uint32_t, df::core::kMhcCopies> layer1_block(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre,
    std::uint32_t position, std::span<const std::uint16_t> history,
    Layer1BlockParams params, Layer1BlockWorkspace work,
    std::span<std::uint16_t> out,
    std::span<std::uint16_t> current_kv_out);
```

只读长度精确；out/current_kv_out 的容量、有效前缀及 next_pre 按值返回沿用 SWA_BLOCK §4。嵌套工作区容量继承原契约，新增暂存至少 H*D 个 BF16，只传有效前缀给 Engram 和纯 SWA 核心；不把多余工作区容量扩成子调用的正式输出范围。Engram 写此暂存，Attention 读取同一实际结果；它与 Block 的 Attention 残差/当前 KV 暂存及全部嵌套工作区分离。[生产]

- **联合预检**：按值快照描述符，借用载荷及完整专家描述符表保持稳定。复用或最小提取生产私有预检/范围枚举，先验证三组全部元数据、跨组件形状、文本标志、位置历史、容量、计数/字节/地址溢出和联合存储关系，再检查全部外部内容；完成前不数值求值、不写调用方存储。不能只在 Engram 成功后首次发现 Block 外部参数错误。生成暂存只参与地址/存储预检，不读未初始化内容；其有限性在实际生成后检查。[生产]
- **存储分离**：有效工作区写前缀取 Engram、Block 全部嵌套写区与新增暂存的并集，完整继承 SWA_BLOCK §4.2 的两两分离、只读共享、正式输出/观测完整范围与尾部保护规则。生成中间量的生产者写与消费者读是同一交接范围，不作为外部只读材料与自身判冲突；不得因此允许其他跨组件别名、原地覆盖或按阶段复用写区。[生产]
- **提交与失败**：Engram 只写工作区暂存。最后复用纯 SWA 核心的成功后提交写正式 out/current_kv_out 并取得 next_pre，不另设最终残差副本；正式 out 首次写入后只允许已预检且不会失败的复制和返回。外部拒绝为 std::invalid_argument、全部调用方存储不变；中间域失败及认证/定宽异常沿上游传播，非有限中间拒绝即使同为 std::invalid_argument 也属于运行失败。运行失败仅有效工作区可变，两个正式输出与全部观测完整范围不变，next_pre 不返回；统一提交只保证异常可见性，不承诺并发事务原子性。[生产]
- **观测与环境**：私有 `df::block::detail::trace_layer1_block` 同参数共核心，另按值接收 §2 三个接缝对应的 span，类型/有效长度相同、允许多余容量且尾部不写，只成功后复制同次暂存或定长系数。观测纳入整层联合预检，不能直接别名工作区暂存。资源与环境完整继承 SWA_BLOCK §4.3：成功路径无动态分配、有界自动存储，普通/观测在成功、外部拒绝及各类运行失败下保持完整 MXCSR，要求硬件异常屏蔽；这些是本入口独立验收义务，不由组件通过直接推定。[生产]

## 4. layer.1 真实绑定与知识路由

`tools/ckpt_layer1_block.py` 与测试专用 `df_layer1_block_ckpt_exec` 联合绑定同一快照的 layers.1.engram、Attention 与完整 FFN。行号/原始行-scale 配对及有界读取沿用 [ENGRAM §5](ENGRAM.md#5-固定层绑定与知识路由)，Block 原始/转换载荷、完整专家表及 dtype/shape/边界核对沿用 [SWA_BLOCK §5](SWA_BLOCK.md#5-固定层绑定与验证路由)，将固定层身份改为 layers.1；不复制载荷格式或新增生产加载器。[组合]

同一组可复现人工有限残差、非默认 pre、position/history 和显式有序行材料实际贯通整层，一次新参照供普通/trace 与多执行器复用，三个正式结果及 §2 三个接缝按位比较，零符号和合法最终 Inf 不设例外。路由从本次实际 Attention 输出产生，不能拼接旧报告、专家选择或输出。报告联合保存上游要求的快照、共享输入、读取边界、原始/转换载荷指纹、源码/模块/执行器身份和退出/stdout/stderr，正式证据须 formal_clean、dirty=false 且运行窗口身份稳定；缺材料、短读、绑定/协议/执行器故障非零退出、不 skip。[组合]

新增错误检出、增量策略与证据只记 P0046；契约和理由不重复入 P。实际交付后按 [D0011](../plan/decisions/d0011-doc-single-source.md) 向 MODEL §4、BUILD §7 登记覆盖与运行入口，不把契约定义当作实现或验收完成，也不把显式材料和真实权重称为 token 驱动推理。[组合]
