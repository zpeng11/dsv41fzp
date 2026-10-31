# RATIO1_KV — ratio-1 同源主 KV／索引 K 双路行契约

本页是 [P0057](../plan/p0057-ratio1-kv-closure.md) 的唯一新增组合与真实绑定契约，取舍见 [D0049](../plan/decisions/d0049-ratio1-kv-composition.md)；状态与验收只归 P/STATUS，契约存在不表示已获审或已交付。**[官方]** 指只读镜像 `third_party/reference/inference/model.py:437–462,518–548,739–763` 的阶段与顺序，**[CPU]** 指本项目的舍入复用、接口、有限域和交付选择，不推定官方 GPU 逐位等价。模型常量、dtype 与层映射唯一引用 [MODEL §1、§2.1、§2.4～§2.5](MODEL.md)，环境限 [BUILD §1](BUILD.md#1-支持环境) ENV-A；下述尺寸、分组及位置关系为规格推导，不是性能测量。

## 1. 材料、位置与正式产物

D、L、I、d、C 分别取 MODEL 的隐藏维度、head_dim、index_head_dim、RoPE 维度与上下文上限。公开入口固定完整模型形状、ratio=1、单 token；不收层号、任意 shape/ratio、外部 latent、频率、batch、prefill 或缓存配置。[CPU]

| 材料或结果 | 长度与含义 |
| --- | --- |
| `x_bf16` | D 个有限 BF16 原始位 |
| `wkv_weight_bf16`、`norm_weight_bf16` | Compressor 的 L*D、L 个有限 BF16，矩阵 `[output,input]` 行连续、无 bias |
| `wk_weight_bf16`、`k_norm_weight_bf16` | Indexer 的 I*L、I 个有限 BF16，矩阵同上 |
| `position` | 当前 token 位置 p，要求 `0 <= p < C`，无奇偶相位限制 |
| 主 KV 行 | L/2 个 packed E2M1 字节、L/16 个 E4M3FN scale 字节 |
| 索引 K 行 | I/2 个 packed E2M1 字节、I/32 个 UE8M0 scale 字节 |

正式结果含 position=p 及两路编码。ratio-1 的旋转锚点与缓存槽号均为 p，不另交付重复槽号或组首字段；不沿用 ratio-2 的完成组位置。入口不接收 wgate、pending、历史或完成标志，不创建缓存、不追加行，也不提供跨调用事务。位置只表达元数据，不认证层号或真实来源；调用方负责缓冲稳定期及后续缓存消费。[官方][CPU]

## 2. 同源双路接线与有限域

完整外部预检后，普通与 trace 先实际执行 [CANDIDATE_INDEXER §2.1](CANDIDATE_INDEXER.md#21-ratio-1-索引行) 的既定索引行链；其上游投影、归一化、索引阶段及 BF16 落点只由原页定义。本入口同次求值保留该链的未旋转 latent 及位置 p 的 YaRN 因子，索引编码进入暂存后再执行新增主路：[官方][CPU]

```text
main_rotated = rotate_forward(latent, factors, tail=d)
main_packed, main_scales = fp4_act_quant(main_rotated, main_kv)
```

只计算一次 `wkv/norm`，只生成一次因子；索引分支先消费未改写的 latent，主分支随后从同一 latent 旋转/量化。主路旋转及预算沿 [ROPE §2](ROPE.md#2-数值语义)，只作用于末尾 d 个通道、前缀逐位复制；主量化与重建沿 [FP4_ACTQUANT §1～§2](FP4_ACTQUANT.md#1-配置与输入输出)。复用组件原语及既有私有因子/单行旋转，不调用旧行生产公开入口再从 trace/工作区取得 latent，不从旋转值、索引投影或反量化结果反推，也不伪造 ratio-2 完成组。不改旧 oracle、公开语义、量化格式或认证预算。[官方][CPU]

外部 x/四份权重全部有限；生成后的中间值进入后继有限输入阶段前须检查，失败属于组合运行失败，不能靠缩放、量化、后续抵消或换算法挽救。主 KV 的幅值上限仅在 main_rotated 进入 main_kv 量化时检查，不反向约束原始 latent 或索引分支。正式结果仅为编码；重建另组合既有 `dequantize_main_kv` / `dequantize_index_k`，不新增解码 API。主行沿 main_kv 的有限重建域；索引合法编码可重建 Inf 的旧语义保留，不为未来检索反向收窄输出域。[CPU]

## 3. Python 参照与最小观测

`ref/ratio1_kv.py` 定义冻结的 `Ratio1KvParams(wkv_weight_bf16, norm_weight_bf16, wk_weight_bf16, k_norm_weight_bf16)` 与 `Ratio1KvOutput(position, main_packed, main_scales, index_packed, index_scales)`；载荷为不可变原始位 tuple，参数是被动材料，每次调用仍校验并快照。[CPU]

```text
ratio1_kv(x_bf16, position, params) -> Ratio1KvOutput
trace_ratio1_kv(...) -> Ratio1KvTrace
```

普通/trace 共核心；不可变 trace 含 output 及同次 `latent_bf16`、`main_rotated_bf16`（各 L），`index_projected_bf16`、`index_normalized_bf16`、`index_rotated_bf16`（各 I）。不重算、不重复保存正式位置/编码，也不聚合投影累加器、RMSNorm、因子或量化内部 trace；projected 仍为内部工作区，不另发布观测。[CPU]

类型/位置/形状先于快照与完整外部内容校验，后者先于求值；一维精确长度、非 bool 整数编码、异常类别、输入不变及并发/自定义序列排除沿 [COMPRESSED_KV §3](COMPRESSED_KV.md#3-python-参照与必要观测)，只将外部材料替换为 §1。数值仅用既有标准库整数/精确算术及上级组件，不初始化 Torch/TileLang/CUDA，不依赖权重或网络；可调用既有私有因子/单行旋转，不改旧参照。[CPU]

私有小尺寸共核心保留 ratio、量化分组、固定 d/C 及组件约束交集：D 为正，L/I 均在 d 至 [MHC §1](MHC.md#1-接口与输入) 的 RMSNorm 长度上限之间，L 为主量化组大小的整数倍、I 为索引组大小的整数倍。不开放公共任意形状。Python 的环境保证只取实际复用组件交集，不外推 C++ 完整 MXCSR。[CPU]

## 4. C++ 接口、存储与整体交付

归 `df_attn`，公共头 `include/df/attn/ratio1_kv.h`，命名空间 `df::attn`；构建与 sanitizer scope 沿 [BUILD](BUILD.md)。描述符按值快照，载荷为调用方拥有、全调用期稳定的 span；BF16/FP32 用 uint16_t/uint32_t 原始位。[CPU]

```cpp
struct Ratio1KvParams {
  std::span<const std::uint16_t> wkv_weight_bf16, norm_weight_bf16;
  std::span<const std::uint16_t> wk_weight_bf16, k_norm_weight_bf16;
};
struct Ratio1KvRows {
  std::span<std::uint8_t> main_packed, main_scales, index_packed, index_scales;
};
struct Ratio1KvResult {
  std::uint32_t position;
  std::span<const std::uint8_t> main_packed, main_scales;
  std::span<const std::uint8_t> index_packed, index_scales;
};
struct Ratio1KvWorkspace {
  df::core::Bf16GroupedLinearWorkspace projection, index_projection;
  df::core::RmsNormWorkspace norm, index_norm;
  df::core::RopeWorkspace index_rope, main_rope;
  std::span<std::uint16_t> projected_bf16, latent_bf16;
  std::span<std::uint16_t> index_projected_bf16, index_normalized_bf16;
  std::span<std::uint16_t> index_rotated_bf16, main_rotated_bf16;
  Ratio1KvRows staged;
};
Ratio1KvResult ratio1_kv(
    std::span<const std::uint16_t> x_bf16, std::uint32_t position,
    Ratio1KvParams params, Ratio1KvWorkspace work, Ratio1KvRows out);
```

只读长度精确取 §1；两投影累加器容量至少 L/I，norm/index_norm 的两个 FP32 span 分别至少 L/I，两个 rope.rotated_bits 各至少 d；projected/latent/main_rotated 至少 L，三个 index BF16 字段各至少 I。staged/out 各字段容量至少 §1 对应行长度，只写有效前缀；返回结果精确借用 out 的四个有效只读前缀，不指向工作区、观测或尾部。[CPU]

联合预检、角色分离、尾部保护、异常类别与资源规则沿 [COMPRESSED_KV §4](COMPRESSED_KV.md#4-c-接口与整体提交)，应用于本入口的全部只读材料、work（含 staged）、out 及观测；不继承 ratio-2 位置语义。所有外部存储关系/容量/溢出检查先于内容读取，完整外部内容通过前不求值或写调用方存储；不以占位中间值预检。两路全部成功后才统一复制 out/观测并返回位置，第一次正式写入后无可失败操作，不以第二遍重算替代暂存；不承诺并发观察下的事务原子性。[CPU]

外部拒绝全部调用方存储不变；运行失败仅有效工作区可变，全部只读材料与完整 out/观测范围不变。尤其索引分支已在 staged 成功后，主路幅值域或旋转失败不得留下正式索引行。私有 `detail::trace_ratio1_kv` 额外按值接收 §3 同名可写 span，纳入同一联合预检，仅成功后复制。成功路径无动态分配/递归或随输入容量增长的自动存储；普通/trace 的成功、外部拒绝、运行失败和认证耗尽须分别验证完整 MXCSR 保持，结果不依赖舍入/FTZ/DAZ，硬件异常须屏蔽；预算只允许私有测试入口缩减。[CPU]

## 5. layer.20 真实绑定与知识路由

`tools/ckpt_ratio1_kv.py` 与测试专用 `df_ratio1_kv_ckpt_exec` 固定同一 checkpoint 快照，只绑定 [CANDIDATE_INDEXER §5](CANDIDATE_INDEXER.md#5-layer20-真实绑定与知识路由) 首项已定义的 layer.20 行生产四张量及其 BF16 存储语义；按原名、MODEL 形状/dtype、字节长度及有界读取区间核验。只选择四个名字及其对应 shard，不要求无关 shard 存在或全量扫描；不读取该节其余查询/检索权重、wgate 或主注意力 attn.wkv，不生成 qr。[官方][CPU]

少量可复现人工有限 BF16 输入从位置零开始，每个位置实际调用新双路入口；不把上步行反馈为本步 x，不维护历史或追加缓存，不运行 candidate/Reindex。一次新参照供普通/trace 与多执行器复用，逐字段比较位置、两路正式编码、§3 接缝及既有 BF16 重建；不得用 trace/工作区/手造行替代正式产物，不拼接旧报告。失败报告失败，不换材料或算法续跑；人工输入不称真实模型激活或完整层轨迹。[CPU]

报告保留快照/四张量读取区间与原始载荷、共享输入/逐步产物、参照/模块/工具/执行器源码及二进制身份、原始退出/stdout/stderr；源码隔离与起止身份门禁沿 [INDEXER §5](INDEXER.md#5-layer2-真实绑定与知识路由)、[CANDIDATE_INDEXER §5](CANDIDATE_INDEXER.md#5-layer20-真实绑定与知识路由) 的原则，只扩展到新入口及实际依赖闭包，不继承旧检索责任。正式证据须完整模型形状、formal_clean、dirty=false、运行窗口身份稳定；缺材料、短读、绑定/协议/执行器或身份故障非零退出、不 skip，合成形状不得冒充 formal。[CPU]

验收方法、错误检出、兼容性核对、增量成本与阶段人工关口只归 P0057，选择理由只归 D0049。旧组件正文保留原位；实际交付后才向 [MODEL §4](MODEL.md#4-精确性链条) 与 [BUILD §7](BUILD.md#7-测试清单) 登记覆盖/入口，不提前登记能力。[CPU]
