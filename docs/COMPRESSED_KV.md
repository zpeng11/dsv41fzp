# COMPRESSED_KV — ratio-2 压缩 latent 的主 KV 与索引 K 双路契约

本页是 [P0050](../plan/p0050-compressed-kv-closure.md) 的唯一新增组合契约；选择理由与审议状态见 [D0042](../plan/decisions/d0042-compressed-kv-composition.md)，实施状态与验收归 P/STATUS。**[官方]** 指只读镜像 `third_party/reference/inference/model.py:281–293,518–548,739–763` 的阶段、位置及消费顺序，**[CPU]** 指本项目的数值复用、接口与失败选择；源码不证明官方 GPU 的归约、融合、cast 或 FTZ 逐位等价。模型常量与 dtype 唯一引用 [MODEL §1、§2.1、§2.4、§2.5](MODEL.md)，环境限 [BUILD §1](BUILD.md#1-支持环境) ENV-A；下述长度、分组和位置关系为规格，不是性能测量。

## 1. 材料、位置与行产物

L、I、d、C 分别取 MODEL 的 head_dim、index_head_dim、RoPE 维度和上下文上限。公开入口固定完整模型形状、ratio=2，仅接收已完成组的未旋转 BF16 latent；无层号、shape、profile、batch 或缓存配置。[CPU]

| 材料或结果 | 布局与编码 |
| --- | --- |
| `latent_bf16` | L 个有限 BF16 原始位；调用方提供同一组的 pre-RoPE latent |
| `wk_weight_bf16` | I*L 个有限 BF16，`[output,input]` 行连续，无 bias |
| `k_norm_weight_bf16` | I 个有限 BF16，继承 MHC 的 RMSNorm weight 域 |
| `position` | 完成该组的当前 token 位置 p，要求 `0 <= p < C` 且为奇数 |
| 位置结果 | `group_start_position=p-1`，`cache_slot=p//2` |
| 主 KV 行 | L/2 个 packed E2M1 字节、L/16 个 E4M3FN scale 字节 |
| 索引 K 行 | I/2 个 packed E2M1 字节、I/32 个 UE8M0 scale 字节 |

两路旋转均用组首绝对位置，不能用 p 或 cache_slot 替代。位置由 p 推导，不另收可互相矛盾的组号或旋转位置；本入口只能验证形状、编码与位置相位，不能认证 latent 的真实来源、已完成历史或 layer.2 身份。后者由 §5 的真实绑定负责。[官方][CPU]

入口不接收 None、完成标志或 Compressor 状态。调用方仅在旧 Compressor 正式返回 completed 时调用；未完成组不调用，也不以零 latent 代替。不创建缓存、不写缓存槽，不提供 Compressor 与本入口之间的跨步事务或状态回滚。[CPU]

## 2. 双路接线与数值域

组件数值规则仅引用各自唯一契约：`wk` 使用 [ATTENTION_PROJECTION §7.1](ATTENTION_PROJECTION.md#71-独立分组收缩)，形状固定为 g=1、n=I、k=L；`k_norm` 使用 [MHC §3.1](MHC.md#31-rmsnorm-与-mhc-投影) 的 RMSNorm 及 MODEL 的主干 epsilon；旋转沿用 [ROPE §2](ROPE.md#2-数值语义) 的 YaRN 正向规则、认证与预算；两种量化沿用 [FP4_ACTQUANT §1～§2](FP4_ACTQUANT.md#1-配置与输入输出)。不重定义舍入、零符号、打包或量化格式。[CPU]

完整外部预检后，普通与 trace 共用以下次序；箭头间材料均为实际 BF16 原始位，不以 FP32 旁路跨越落点：[官方][CPU]

```text
index_projected_bf16 = bf16_grouped_linear(latent_bf16, g=1, n=I, k=L, wk)
index_normalized_bf16 = rms_norm(index_projected_bf16, k_norm_weight_bf16)
factors = YaRN_factors(group_start_position)
index_rotated_bf16 = rotate_forward(index_normalized_bf16, factors, tail=d)
index_packed, index_scales = fp4_act_quant(index_rotated_bf16, index_qk)
main_rotated_bf16 = rotate_forward(latent_bf16, factors, tail=d)
main_packed, main_scales = fp4_act_quant(main_rotated_bf16, main_kv)
```

因子由同一位置生成并供两路复用；每行只旋转末尾 d 个通道，未旋转前缀逐位复制。索引投影消费未改写的原始 latent，不能从主 KV 旋转结果或任一路反量化结果投影。生产仅提取必要的私有因子/单行旋转共核心，支持本组合的两种固定行宽；不填充假 Q、不扩展旧公开 RoPE 形状、不复制旋转算术。Python 复用既有私有因子与可指定行宽的旋转核心，不因组合修改旧 oracle。[CPU]

外部 latent/权重须全部有限；Compressor 的合法 BF16 Inf 若作为本入口输入，按外部有限域拒绝，不修改其旧输出契约。中间投影、归一化和旋转的运行域完整继承各组件：合法 BF16 Inf 一旦进入后继有限输入阶段即为组合运行失败；每步 FP32 失败不能由后续抵消挽救。主 KV 的幅值限制只在旋转后进入 main_kv 量化时按 FP4_ACTQUANT 检查，不给原始 latent 添加保守幅值上界，不饱和或换算法兜底。[CPU]

正式结果只含两路编码与位置。BF16 重建另组合既有 `dequantize_main_kv` / `dequantize_index_k`，不增加重建输出或新解码 API；索引配置合法重建 Inf 的语义保留，不以未实现的打分消费者反向收窄编码域。[CPU]

## 3. Python 参照与必要观测

`ref/compressed_kv.py` 定义冻结 `CompressedKvParams(wk_weight_bf16, k_norm_weight_bf16)`、`CompressedKvLocation(group_start_position, cache_slot)` 与 `CompressedKvOutput(location, main_packed, main_scales, index_packed, index_scales)`。参数是被动描述，每次入口仍完整校验并快照；行产物为不可变原始位 tuple。[CPU]

```text
compressed_kv(latent_bf16, position, params) -> CompressedKvOutput
trace_compressed_kv(...) -> CompressedKvTrace
```

不可变 trace 含 `output` 和以下同次接缝，不重算、不复制最终编码或位置，不聚合投影累加器、RMSNorm 内部阶段、RoPE 因子/旋转 FP32 轨迹或量化内部 trace：[CPU]

| 字段 | 编码与长度 |
| --- | --- |
| `index_projected_bf16` | BF16，I |
| `index_normalized_bf16` | BF16，I |
| `index_rotated_bf16` | BF16，I |
| `main_rotated_bf16` | BF16，L |

先核验全部类型、元数据、形状与位置，再快照并完整验证全部外部材料，最后求值。序列一维、长度精确，编码和位置只收非 bool 整数；不隐式 flatten、广播、转换 dtype 或接受外部频率。类型/维数错误为 TypeError，长度、编码、位置与外部/运行数值域失败为 ValueError，继承认证耗尽的 ArithmeticError；失败不返回部分结果或 trace，输入不变，不保证自定义序列或并发主动修改其他材料时的一致性。[CPU]

数值只用既有标准库整数/有理数构件与组件入口，不初始化 Torch/TileLang/CUDA，不依赖权重或网络；私有小尺寸验证共核心并保留 ratio、分组和固定旋转维度，形状须落在组件约束交集。Python 的硬件异常屏蔽及环境边界按所复用组件交集验证，不将 C++ 的完整 MXCSR 保证外推给参照。[CPU]

## 4. C++ 接口与整体提交

公共头 `include/df/attn/compressed_kv.h`，命名空间 `df::attn`，实现归 df_attn；构建依赖及 core sanitizer scope 沿用 [BUILD](BUILD.md)。BF16/FP32 分别用 uint16_t/uint32_t 原始位。[CPU]

```cpp
struct CompressedKvParams {
  std::span<const std::uint16_t> wk_weight_bf16, k_norm_weight_bf16;
};
struct CompressedKvLocation {
  std::uint32_t group_start_position, cache_slot;
};
struct CompressedKvRows {
  std::span<std::uint8_t> main_packed, main_scales, index_packed, index_scales;
};
struct CompressedKvWorkspace {
  df::core::Bf16GroupedLinearWorkspace wk;
  df::core::RmsNormWorkspace k_norm;
  df::core::RopeWorkspace index_rope, main_rope;
  std::span<std::uint16_t> index_projected_bf16, index_normalized_bf16;
  std::span<std::uint16_t> index_rotated_bf16, main_rotated_bf16;
  CompressedKvRows staged;
};
CompressedKvLocation compressed_kv(
    std::span<const std::uint16_t> latent_bf16, std::uint32_t position,
    CompressedKvParams params, CompressedKvWorkspace work, CompressedKvRows out);
```

描述符按值快照，载荷非拥有且全调用期稳定、有效。只读长度精确符合 §1；work.wk 及 work.k_norm 容量按既有组件取 I，两份 rope.rotated_bits 各至少 d，四份 BF16 工作区容量按 §3 表。staged 与 out 各字段容量至少为 §1 的对应行长度，只写有效前缀；位置按值返回，不另建位置输出缓冲。[CPU]

- **联合预检**：全部元数据、容量、计数/字节/地址溢出及存储关系先于外部内容读取；全部外部编码通过前不求值、不写调用方存储。尚未生成的中间值只预检存储，不以占位数值调用组件做合法性检查。
- **存储**：沿用 ATTENTION_PROJECTION §8.2～§8.3 的角色规则：有效工作区写前缀（含 staged）两两分离，并与全部只读材料及完整 out/观测范围分离；全部正式输出/观测完整范围两两分离，其有效写前缀与只读材料分离。只读可共享，精确相邻允许；工作区无效尾部只按实际承载的其他合法角色受写，不承诺逐工作区独立尾部不变。正式输出/观测尾部始终保护，不原地覆盖或跨阶段重用有效工作区。
- **提交**：所有阶段落工作区，量化写 staged。两路全部成功后才执行不会失败的 out/观测复制并返回位置；第一次正式写入后不再检查、求值、分配或调用可失败组件，不以第二遍重算省略暂存。整体交付不承诺并发观察下的事务原子性。
- **失败**：外部拒绝及运行数值域失败为 std::invalid_argument，认证耗尽为 std::runtime_error，内部定宽容量不足为 std::overflow_error；继承组件异常类别，不把已生成中间值的失败记成外部拒绝。外部拒绝时全部调用方存储不变，运行失败仅有效工作区可变；只读材料、全部正式输出与观测完整范围不变，不返回部分位置。
- **观测/资源/环境**：私有 `df::attn::detail::trace_compressed_kv` 共核心，按值 span 描述符对应 §3 四字段，容量分别至少 I/I/I/L；全部联合预检，仅成功后复制同次暂存。成功路径不动态分配、不递归、不创建随输入容量增长的自动存储，异常对象运行库分配除外。普通/trace 成功、外部拒绝和运行失败均须验证完整 MXCSR 不变，结果不依赖舍入或 FTZ/DAZ，硬件异常须屏蔽；不扩大旧认证预算，仅私有测试入口允许缩减预算检验耗尽传播。[CPU]

## 5. layer.2 绑定与知识路由

`tools/ckpt_compressed_kv.py` 与测试专用 `df_compressed_kv_ckpt_exec` 固定同一快照的 `layers.2.attn.compressor.{wkv.weight,wgate.weight,norm.weight}` 及 `layers.2.attn.indexer.{wk.weight,k_norm.weight}`，按实际名称、MODEL 的形状、BF16 存储 dtype、字节长度及载荷边界核验；Compressor 权重的运行时拓宽沿用 [COMPRESSOR §5](COMPRESSOR.md#5-layer2-绑定与知识路由)，索引 wk 不改量化格式或权重布局。[官方][CPU]

可复现人工有限 BF16 输入从初始空状态逐步贯通多个完整组和 pending 尾部；上一正式状态进入下一 Compressor 步，完成时实际返回的 latent 原样送入本入口，未完成时不调用。双路失败不撤销已经成功返回的 Compressor 状态；验证驱动报告失败，不以替换 latent、状态或重试另一算法续跑。这是测试侧组合，不新增生产会话或一体化事务 API。[CPU]

一次新组合参照供普通/trace 和多执行器复用，逐字段比较完成标志、正式状态、latent、位置、两路编码及 §3 接缝，核对既有反量化的 BF16 重建；输入是人工激活，不称真实模型激活。报告保存快照/实际张量及读取区间、原始载荷与共享输入指纹、位置/初始状态/逐步结果、源码/模块/执行器身份及退出/stdout/stderr；正式证据须 formal_clean、dirty=false、运行窗口身份稳定。缺材料、短读、绑定/协议/执行器故障非零退出、不 skip，不拼接旧报告。[CPU]

验收方法、错误检出及增量成本归 P0050，选择理由归 D0042；实际交付后才向 [MODEL §4](MODEL.md#4-精确性链条)、[BUILD §7](BUILD.md#7-测试清单) 登记覆盖与运行入口。组件数值正文不在本页复制，状态不写入 docs。[CPU]
