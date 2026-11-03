# RATIO1_ATTENTION_RUNTIME — 单序列 ratio-1 Full 主注意力跨步状态契约

本页是 [P0061](../plan/p0061-ratio1-attention-runtime-closure.md) 的唯一新增状态、步进与发布契约，取舍及审议状态见 [D0053](../plan/decisions/d0053-ratio1-attention-runtime-state.md)，实施与验收只归 P/STATUS。**[官方]** 指只读镜像 `third_party/reference/inference/model.py:700–789` 的源层当步行可见性、局部窗口及检索接线；**[CPU]** 指本项目显式状态、存储与统一交付选择，不推定官方 GPU 逐位等价。模型常量、形状及 dtype 唯一引用 [MODEL §1、§2.1、§2.4～§2.5](MODEL.md)，环境限 [BUILD §1](BUILD.md#1-支持环境) ENV-A；下述关系为规格，不是性能测量。

## 1. 输入、状态与正式结果

D、L、I、W、K、C 及候选块规格沿 [RATIO1_ATTENTION §1](RATIO1_ATTENTION.md#1-材料历史与正式结果)。公开入口固定完整模型形状、ratio=1、Full、单序列单 token；输入是本层已完成 attn_norm 的 D 个有限 BF16 原始位，不接收外部 Q/qr、latent、新行、预选槽/池、层号或 shape 配置。参数复用 [RATIO1_KV](RATIO1_KV.md) 的双路行参数与 RATIO1_ATTENTION 的注意力参数。[CPU]

调用前令 `p=state.next_position`，要求 `position==p` 且 `0<=p<C`；本步可见行数 `N=p+1`，局部历史行数 `h=min(p,W-1)`。状态只含唯一进度及下表载荷，不保存另一个行数、槽号、pending、奇偶相位或隐藏全局材料：[CPU]

| 状态字段 | 调用前有效前缀 |
| --- | --- |
| `next_position` | 下次调用的绝对位置 p |
| `main_packed`、`main_scales` | p 行，分别 p*L/2、p*L/16 字节 |
| `index_packed`、`index_scales` | 与主行同槽同源的 p 行，分别 p*I/2、p*I/32 字节 |
| `swa_bf16` | h*L 个有限 BF16，本层位置 `p-h..p-1` 的正式局部行，最老在前 |

规范空状态为 p=0、全部有效历史为空，C++ 未使用容量不要求清零。终点 `next_position=C` 可作为最后一步结果，不能继续调用；本契约不提供初始化、导入、重置或截断 API。[CPU]

历史编码、槽 j 的旋转锚点 j、YaRN 局部行来源只沿 RATIO1_KV 与 RATIO1_ATTENTION §1。调用方须保持同层、同套参数、真实连续状态和未被篡改的已提交前缀；入口核验位置、长度/容量及编码，不认证层号、实际同源性或跨调用参数身份，不新增指纹、锁或所有权。[CPU]

正式结果为更新后的状态及既有 `Ratio1AttentionOutput` / `Ratio1AttentionResult`：hidden、current KV、selected 与 CandidatePool 的语义不变，全部同次成功交付。状态进度为 p+1，发布池的 position 仍为 p、visible_rows=N；选择不改成 ratio-2 描述符。C++ 返回值精确借用调用方正式输出的有效前缀，可直接交给既有 `make_ratio1_reuse_selection`，池亦可交给既有 Reindex。[CPU]

发布结果及源状态的共享前缀须在全部下游消费者结束前保持稳定；不得推进源状态或复用相关输出缓冲，除非另保留稳定材料。下游只取 N 行的精确只读前缀，不传容量尾部，不借源层窗口充当本层窗口。后继消费者失败不回滚本入口已提交的状态，不建立跨调用事务或调度器。[CPU]

## 2. 同次步进、可见性与提交

全部外部预检完成后，依次消费同次正式产物；行生产与 Full 内部算术、BF16 落点、同源 qr、检索、候选映射及输出域分别只沿 [RATIO1_KV §2](RATIO1_KV.md#2-同源双路接线与有限域)、[RATIO1_ATTENTION §2](RATIO1_ATTENTION.md#2-同次接线候选映射与失败域)。[CPU]

```text
new_rows = ratio1_kv(input, p, params.kv)
visible_history = old_dual_prefix ++ [new_rows]
attention = ratio1_full(input, p, old_swa, visible_history, params.attention)
commit(new_rows, last_W_minus_1(old_swa ++ [attention.current_kv]),
       attention.hidden, attention.current_kv,
       attention.selection.selected, attention.selection.pool, next_position=p+1)
```

- 每步恰新增同槽双路行 p，不分奇偶，不将 ratio-1 行伪装为 ratio-2 完成组。Full 在 N 行完整历史上检索并按本次选择消费主行；不得延迟当前行到下一 token、用旧选择/池、重复旋转/量化历史或合并局部/全局重复位置。[官方][CPU]
- Attention 及行生产实际消费同一 input；Full 的 qr 只生成一次，主/索引各自消费的规则沿原契约。不从 trace、旧工作区或重算检索取得生产输入和发布材料。[CPU]
- 成功后双路行数为 N，窗口为最近 `min(p+1,W-1)` 行，仅追加本次 Attention 正式 current KV；已满时丢弃最老行，已提交双路前缀不淘汰、不改写。[CPU]
- 所有可失败的检查、求值及认证结束后才首次写正式状态、输出或观测；此后只允许已预检且不会失败的复制、窗口内部移动、进度更新和描述符构造/返回，不用第二遍重算省暂存。保证调用返回/抛出边界的整体交付，不承诺并发观察原子性或历史回滚。[CPU]

新索引行即使已成功编码，仍可能在 BF16 重建后非有限；这属于本步生成后的运行失败，不能作为外部历史拒绝，也不能提前提交该行。其他生成值到达后继有限消费者时按旧域检查；不收窄旧生产者输出域、饱和、换算法或扩展认证预算。最终 hidden 保留输出投影合法 Inf/NaN 域。[CPU]

## 3. Python 参照与最小观测

拟新增 `ref/ratio1_attention_runtime.py`，定义冻结的 `Ratio1AttentionRuntimeState`（§1 同名六字段）、`Ratio1AttentionRuntimeParams(kv, attention)` 与 `Ratio1AttentionRuntimeOutput(state, attention)`；kv/attention 参数分别复用既有 `Ratio1KvParams` / `Ratio1AttentionParams`，输出 attention 为既有 `Ratio1AttentionOutput`。序列为不可变原始位 tuple，状态只含有效前缀，无容量尾部；可将 `output.attention` 直接交给既有选择适配。[CPU]

```text
ratio1_attention_step(input_bf16, position, state, params)
    -> Ratio1AttentionRuntimeOutput
trace_ratio1_attention_step(...) -> Ratio1AttentionRuntimeTrace
```

普通/trace 共核心；trace 只含 output 及 Full 同次投影、实际供检索消费的 `qr_bf16`，长度与编码沿 RATIO1_ATTENTION §3。不重复新行、窗口、选择或池，不聚合旧完整 trace，不为观测重算投影。新编排组合既有正式行结果及现成私有投影/检索/注意力阶段结果，不修改旧 oracle，不调用旧 Full trace 取得 qr 或将其当生产协议；组件数值只保留原真源。[CPU]

先核对所有外部类型、位置和形状，再取得全部外部载荷的不可变快照并完整校验，最后求值；含行生产参数、晚执行的输出参数、全部已提交双路前缀及索引行 BF16 重建有限性。只检查 p 行旧前缀，不伪造第 N 行或用占位 normalized/qr/新行调用组件代替预检；未生成行待生成后按 §2 校验。可复用旧私有元数据、快照及编码检查，仅在新模块补状态差异。[CPU]

一维精确长度、非 bool 整数、TypeError / ValueError / ArithmeticError 分类及自定义序列/并发主动修改的排除沿 [RATIO1_ATTENTION §3](RATIO1_ATTENTION.md#3-python-参照与最小观测)。失败不返回部分状态、结果或 trace，输入不变。只组合既有标准库精确算术，不依赖 Torch/TileLang/CUDA、网络或权重；Python 可用不可变 tuple 拼接逻辑历史，不以此要求 C++ 复制历史。私有小尺寸共核心保留 ratio、模型选择/块规格、量化分组、固定 RoPE 及组件约束交集；环境保证取组件交集，不外推 C++ 完整 MXCSR。[CPU]

## 4. C++ 接口、容量与存储

拟新增公共头 `include/df/attn/ratio1_attention_runtime.h`，归 `df_attn`、命名空间 `df::attn`。编码、依赖及 core sanitizer scope 沿 [RATIO1_ATTENTION §4](RATIO1_ATTENTION.md#4-c-接口工作区与统一交付)；状态按引用，其余描述符按值快照，所有借用载荷在全调用期稳定。[CPU]

```cpp
struct Ratio1AttentionRuntimeState {
  std::uint32_t next_position;
  Ratio1KvRows compressed;
  std::span<std::uint16_t> swa_bf16;
};
struct Ratio1AttentionRuntimeParams {
  Ratio1KvParams kv;
  Ratio1AttentionParams attention;
};
struct Ratio1AttentionRuntimeWorkspace {
  Ratio1KvWorkspace kv;
  Ratio1AttentionWorkspace attention;
  Ratio1KvRows new_rows;
  Ratio1AttentionBuffers staged;
};
Ratio1AttentionResult ratio1_attention_step(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    Ratio1AttentionRuntimeState& state, Ratio1AttentionRuntimeParams params,
    Ratio1AttentionRuntimeWorkspace work, Ratio1AttentionBuffers out);
```

### 4.1 容量与暂存

- `state.compressed` 四字段按 §1 顺序提供容量，至少 N*L/2、N*L/16、N*I/2、N*I/32；`state.swa_bf16` 至少 `min(p+1,W-1)*L`。有效旧前缀沿 §1，未使用容量不读取、不校验内容，四字段不要求相同可容纳行数。[CPU]
- `work.kv` 容量沿 [RATIO1_KV §4](RATIO1_KV.md#4-c-接口存储与整体交付)，`work.attention` 沿 RATIO1_ATTENTION §4 的本步 N/h 规则；`work.new_rows` 四字段各至少一行。`work.staged` 和 out 分别沿既有 Ratio1AttentionBuffers 的 D/L/M/P 容量，其中 M/P 沿 RATIO1_ATTENTION §1 取本步 N；仅写有效前缀，out 的多余容量保持不变。[CPU]
- 行生产的正式结果先落 `work.new_rows`，Full 的正式四类结果先落 `work.staged`；均与嵌套组件自身的 staged/输出暂存及其他有效写区分离，不按阶段生命周期复用。不将组件内部缓冲同时当作组件正式输出；向组件只传精确有效前缀，最终返回值仅借用 out，不指向任何工作区。[CPU]

### 4.2 分段历史与联合预检

C++ Full 与 Candidate Indexer 读取私有“已提交连续前缀＋当步单行”视图：槽 `<p` 来自 state，槽 p 来自 work.new_rows，两路共享逻辑槽序。视图只改变取行地址，不改变打分、选择/池、候选源映射或归约顺序；旧公开快照入口仍接连续完整历史，不公开任意分片配置。允许必要私有行访问、预检/范围枚举与同次结果接缝提取，不复制完整编码或 BF16 历史、不重写算法、不先写正式尾槽后撤销。[CPU]

先快照 state 与全部描述符，核对位置、形状、容量、计数/字节/地址溢出及存储关系，再完整检查 input、全部参数和已提交前缀的编码/有限域；全部外部校验通过前不求值或写任何调用方存储。新行/qr 等只预检存储，数值待生成后校验；生成新索引行的重建失败按 §2 处理。[CPU]

state 对象本身及全部完整载荷范围、out 四字段及观测的完整范围两两分离，并与全部外部只读材料分离；全部有效工作区写前缀（含嵌套和新增暂存）两两分离，并与上述保护范围和外部只读材料分离。state 已提交前缀允许同次先读、成功后按规则追加/滚动，这是本入口新增责任，不放宽旧组件原地限制。只读材料可共享，精确相邻合法；无效工作区尾部可承载其他合法角色，不承诺各工作区尾部独立不变。[CPU]

### 4.3 失败、观测与资源

- 外部错误（含容量及元数据溢出）和运行数值域失败为 `std::invalid_argument`，认证耗尽为 `std::runtime_error`，内部定宽容量不足为 `std::overflow_error`。外部拒绝时全部调用方存储不变；运行失败只允许有效工作区改变，state 对象及全部载荷、外部只读材料、out 与观测完整范围不变，不返回描述符。修正失败原因后用原状态与同输入重试，与相同材料的无失败路径一致。[CPU]
- 成功只写双路新槽、窗口更新前缀、out/观测有效前缀及 next_position；已提交双路前缀、state 的各 span 描述符和各未使用容量尾部不变。首次正式写入后无可失败操作，返回描述符的字段、借用与发布元数据沿 §1。[CPU]
- 私有 `detail::trace_ratio1_attention_step` 与普通入口共核心，额外按值接收 §3 qr 的观测 span，容量至少 R（R 沿 RATIO1_ATTENTION 的 q_lora）；纳入同一联合预检，仅成功后复制同次值。观测不承担生产交接。[CPU]
- 成功路径无动态分配、递归、随 N 增长的自动存储或完整历史副本，异常对象运行库分配除外；状态及 Full 检索工作区仍随历史增长，不作常量总内存或性能论断。普通/trace 的成功、外部拒绝、运行失败与认证耗尽均须独立验证完整 MXCSR 保持，结果不依赖舍入/FTZ/DAZ，硬件异常须屏蔽；原认证预算不变，仅私有测试允许缩减以验证传播。[CPU]

## 5. layer.20 绑定与知识路由

拟新增 `tools/ckpt_ratio1_attention_runtime.py` 与测试专用 `df_ratio1_attention_runtime_ckpt_exec`，同一 checkpoint 快照的名字、形状/dtype、有界读取区间、原始及 wo_a 转换载荷身份全部沿 [RATIO1_ATTENTION §5](RATIO1_ATTENTION.md#5-layer20-真实绑定与知识路由)，不重复清单或新增生产加载器；原测试侧行生产参数在本项作为新入口参数使用。[CPU]

可复现人工有限 BF16 输入从规范空状态逐步推进，上一正式状态直接进入下步；新入口完成双路行、Full、窗口与发布，工具不替它追加历史或滚动窗口，不将上步 hidden 当作下步输入。一次新编排参照供普通/trace 和多执行器复用，比较逐步完整有效状态、既有四类正式结果及 §3 qr；有限值/Inf 按位，最终 hidden 的 NaN 仅沿既有分类规则。不调用 Reindex/Reuse 构造第二条真实链，不用旧数值报告或手造产物代替本项运行；人工输入不是模型真实激活轨迹。[CPU]

报告身份与故障门禁沿上述 RATIO1_ATTENTION §5，扩展至新状态/容量、逐步提交结果、参照/工具/执行器及实际依赖闭包。正式证据须完整模型形状、formal_clean、dirty=false、运行窗口身份稳定；缺材料、短读、转换、绑定/协议/执行器或身份故障非零退出、不 skip，合成形状不冒充 formal。[CPU]

验收方法、错误检出、增量成本及阶段人工关口只归 P0061，理由只归 D0053；旧算术及消费者正文保留原位，实际交付后才向 [MODEL §4](MODEL.md#4-精确性链条) / [BUILD §7](BUILD.md#7-测试清单) 登记覆盖/入口。本页只承担 Full 单层步进，不承担下游状态推进、共享所有权或完整层责任。[CPU]
