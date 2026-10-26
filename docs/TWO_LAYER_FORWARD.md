# TWO_LAYER_FORWARD — 显式材料上的 layer.0→layer.1 单 token 连续前向契约

[P0047](../plan/p0047-two-layer-forward-closure.md) 的唯一新增组合契约；取舍见 [D0039](../plan/decisions/d0039-two-layer-forward-composition.md)，状态及证据归 P/STATUS。**[官方]** 指只读镜像 `third_party/reference/inference/model.py:976–994,1257–1267`；**[组合]**、**[生产]** 为本项目 CPU 接线与 C++ 存储规则。H/D/L 引用 [MODEL §1](MODEL.md#1-概览)，环境限 [BUILD §1](BUILD.md#1-支持环境) ENV-A；接口尺寸不构成性能或官方 GPU 等价证据。

## 1. 输入与连续接线

入口固定 layer.0→layer.1、单 token、单进程、完整模型形状的文本路径。[组合]

- 残差、初始 pre、position 的布局及值域继承 [SWA_BLOCK §1](SWA_BLOCK.md#1-输入与结果)；初始 pre 由调用方提供，不注入或重算默认值。
- 两份 history 分别继承同一 position 的窗口规则和对应层来源前提，不互换，也不把前层当前 KV 当作后层历史；入口不证明来源、不修改历史或持有跨调用状态。
- 参数为 `layer0: SwaBlockParams`、`layer1: Layer1BlockParams`，分别属于对应层；后者的显式有序行材料继承 [LAYER1_BLOCK §1](LAYER1_BLOCK.md#1-输入接线与结果)。两层 FFN `image_token` 均须为 false，可选视觉 bias 仍完整验证但不选择；不新增格式、token_mask、选行或 I/O。

所有阶段消费同次正式结果：[官方][组合]

```text
first = swa_block(residual, incoming_pre, position, layer0_history, params.layer0)
require_finite(first.output_bf16)
last = layer1_block(first.output_bf16, first.next_pre_bits,
                    position, layer1_history, params.layer1)
return last.output_bf16, last.next_pre_bits,
       first.current_kv_bf16, last.current_kv_bf16
```

前层实际 BF16 残差进入后层 Engram，FFN pre 原样传入后层且不被 Engram 修改；不以原始输入、重算值或高精度旁路替代。内部阶段及失败域继承 [SWA_BLOCK §2](SWA_BLOCK.md#2-接线与数值域)、LAYER1_BLOCK §1。新增接缝中，前层合法最终 Inf 在 Engram 前成为双层运行失败，不追溯为外部错误，不钳位或缩改旧输出域；后层最终 Inf 不再筛除，成功不含 NaN。四个正式结果共同成功交付，之后调用方才可分别续接历史。[组合]

## 2. Python 参照与观测

`ref/two_layer_forward.py` 定义冻结 `TwoLayerForwardParams(layer0, layer1)`，类型如 §1；不可变 `TwoLayerForwardOutput` 含原始位 tuple：`output_bf16`（H*D）、`next_pre_bits`（H）、`layer0_current_kv_bf16`（L）、`layer1_current_kv_bf16`（L），分别对应 §1 返回值。[组合]

```text
two_layer_forward(residual_bf16, incoming_pre_bits, position,
                  layer0_history_bf16, layer1_history_bf16,
                  params: TwoLayerForwardParams) -> TwoLayerForwardOutput
trace_two_layer_forward(...) -> TwoLayerForwardTrace
```

普通/trace 共核心，复用两层已有数值核心，不调用层 trace。不可变 `TwoLayerForwardTrace` 只含 `output` 及同次实际交接的 `layer0_residual_bf16`（H*D 个 BF16）、`layer0_next_pre_bits`（H 个 FP32）；不聚合内部轨迹或重算。[组合]

先检查全部外部元数据/类型/跨层形状，再不可变快照并完整验证全部外部内容，最后才求值；含两层历史、全部专家和未选视觉 bias。尚未生成的后层残差/pre 不读、不用初始输入或占位数值代替参数预检。复用旧私有检查；缺少参数专用检查时仅在新模块补最小适配，不改旧 oracle、不复制算术。求值时允许重验已快照材料和实际中间输入。私有小尺寸入口共核心、取组件约束交集，不扩大公开域。[组合]

一维/精确长度/非 bool 编码与 position、bool 文本标志、异常和 Python 环境完整继承 [SWA_BLOCK §3](SWA_BLOCK.md#3-python-参照与观测)、[LAYER1_BLOCK §2](LAYER1_BLOCK.md#2-python-参照与最小观测) 的共同边界；失败不返回部分结果或 trace，输入不变，不承诺完整 MXCSR 不变。[组合]

## 3. C++ 接口与整体提交

公共头 `include/df/block/two_layer_forward.h`，实现归 df_block；依赖、构建及 scope 继承 [SWA_BLOCK §4](SWA_BLOCK.md#4-c-生产接口与存储)，不新增反向依赖。描述符按值快照、载荷非拥有且调用期间稳定，BF16/FP32 用 uint16_t/uint32_t 原始位。[生产]

```cpp
struct TwoLayerForwardParams {
  SwaBlockParams layer0;
  Layer1BlockParams layer1;
};
struct TwoLayerForwardWorkspace {
  SwaBlockWorkspace layer0;
  Layer1BlockWorkspace layer1;
  std::span<std::uint16_t> layer0_residual_bf16;
  std::span<std::uint16_t> layer0_current_kv_bf16;
  std::span<std::uint16_t> layer1_current_kv_bf16;
};
std::array<std::uint32_t, df::core::kMhcCopies> two_layer_forward(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre,
    std::uint32_t position,
    std::span<const std::uint16_t> layer0_history,
    std::span<const std::uint16_t> layer1_history,
    TwoLayerForwardParams params, TwoLayerForwardWorkspace work,
    std::span<std::uint16_t> out,
    std::span<std::uint16_t> layer0_current_kv_out,
    std::span<std::uint16_t> layer1_current_kv_out);
```

只读长度精确；out 至少 H*D，两个 KV 输出各至少 L，仅写有效前缀，最终 pre 按值返回。嵌套容量继承旧层，三个新增暂存分别至少 H*D/L/L，与全部嵌套暂存分离；子调用只接收有效前缀。[生产]

- **联合预检**：两层全部元数据、形状/文本约束、位置/历史、容量、计数/字节/地址及联合存储关系先于外部内容读取；全部外部内容通过后才求值或写调用方存储。允许必要生产私有预检/参数检查/范围枚举提取，不用运行或伪输入检查后层。生成残差及私有定长 pre 仅参与长度/地址预检，内容在实际产生后消费。
- **存储**：写集合为两层全部嵌套有效写前缀及三个新增暂存，完整继承 SWA_BLOCK §4.2 的分离、只读共享、精确相邻与尾部规则；包含完整专家描述符表的外部只读范围也受保护。不按阶段复用写区。新增残差的生产者写/消费者读为同一交接范围，不与自身判冲突，但不放宽对其他材料/写区/输出/观测的分离；Engram 内部交接沿用旧规则。
- **提交**：layer.0 写新增残差/KV 暂存，pre 留有界私有定长存储；实际残差有限后才进入 layer.1。后层 KV 写新增暂存，最终残差直接复用 layer.1 的成功后 out 提交链，不新增最终残差副本。正式 out 首写后只允许已预检且不会失败的两份 KV/观测复制与 pre 返回，不新增验证、分配或求值。
- **失败**：外部拒绝为 std::invalid_argument，全部调用方存储不变；中间域/认证/定宽异常继承上游，生成非有限虽可同为 std::invalid_argument，仍属运行失败。此时仅有效工作区可变，全部只读材料、三个正式输出及观测完整范围不变，pre 不返回；不是并发事务原子性承诺。
- **观测/资源/环境**：私有 `df::block::detail::trace_two_layer_forward` 共核心，以按值 span 描述符接收 §2 两个接缝；允许多余容量、尾部不写，纳入联合预检，仅整体成功后从同次暂存/定长 pre 复制，不直接别名工作区。资源与完整 MXCSR 保证继承 SWA_BLOCK §4.3、[LAYER1_BLOCK §3](LAYER1_BLOCK.md#3-c-生产接口与整层提交)，须本入口独立验证，不从组件通过推定，也不外推给 Python。

## 4. 双层真实绑定与知识路由

`tools/ckpt_two_layer_forward.py` 与测试专用 `df_two_layer_forward_ckpt_exec` 同次绑定同一快照的两层文本材料，分别继承 [SWA_BLOCK §5](SWA_BLOCK.md#5-固定层绑定与验证路由)、[LAYER1_BLOCK §4](LAYER1_BLOCK.md#4-layer1-真实绑定与知识路由) 的读取/映射、原始/转换载荷、完整专家表、Engram 有序行及同行 scale 规则，不新增生产加载器或 pack。实际张量名、层标和区间身份须保留到执行器各层描述符，不能因同形状或内部名称重映射混淆。[组合]

同一人工有限残差、非默认初始 pre、position、两层可区分历史及显式行贯穿双层，后层路由来自实际连续结果。一次新双层参照供普通/trace 与多执行器复用，四个正式结果和两个跨层接缝按位比较；零符号/合法最终 Inf 不设例外，样本未触及边界如实限定。不得拼接旧报告、旧层结果或旧期望缓存。[组合]

报告联合保存上游要求的共享输入、分层绑定/原始与转换载荷、行/scale 区间、源码/模块/执行器身份、逐字段比较及退出/stdout/stderr；正式证据须 formal_clean、dirty=false、运行窗口身份稳定。缺材料、短读、绑定/协议/执行器故障非零退出，不 skip。[组合]

验收方法/证据归 P0047。实际交付后依 [D0011](../plan/decisions/d0011-doc-single-source.md) 向 MODEL §4、BUILD §7 分别登记覆盖与运行入口，不把契约定义当作能力成立，不重复既有组件边界。[组合]
