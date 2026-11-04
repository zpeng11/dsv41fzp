# RATIO1_ATTENTION_SUBLAYER — 单序列 ratio-1 Full 残差子层差异契约

本页是 [P0064](../plan/p0064-ratio1-attention-sublayer-closure.md) 的新增组合契约；取舍及审议状态见 [D0056](../plan/decisions/d0056-ratio1-attention-sublayer-commit.md)，实施与验收只归 P/STATUS。**[官方]** 指只读镜像 `third_party/reference/inference/model.py:739–789,948–986` 的注意力与 Single-Pass 残差接线；**[CPU]** 指本项目接口、存储及失败边界。模型常量、形状与 dtype 只引用 [MODEL §1、§2.1、§2.4～§2.5、§2.8](MODEL.md)，环境限 [BUILD §1](BUILD.md#1-支持环境) ENV-A；下述容量关系是规格，不是性能测量。

## 1. 继承边界与正式结果

公开入口固定完整模型形状、单序列单 token、ratio-1 Full，不接收层号或任意 shape。H/D 沿 [MHC §1](MHC.md#1-接口与输入)，L/I/W/C 及本步 N、h、M/P 沿 [RATIO1_ATTENTION_RUNTIME §1、§4.1](RATIO1_ATTENTION_RUNTIME.md) 与其上级；不重新定义常量。[CPU]

| 材料或结果 | 本入口责任 |
| --- | --- |
| `residual_bf16`、`incoming_pre_bits` | H*D 有限 BF16 与 H 有限 FP32 原始位；布局、显式上游 pre 及无默认值规则沿 [SWA_SUBLAYER §1](SWA_SUBLAYER.md#1-输入与结果) |
| hc、attn_norm 参数 | MHC 的 HcParams（dim=D）与 D 个有限 BF16 norm 权重，区别于投影内部 q_norm/kv_norm |
| `position`、state、Full 参数 | 完整沿 RATIO1_ATTENTION_RUNTIME §1：唯一进度、规范空状态、有效前缀、参数身份前提及终点规则不变，不新增子层状态类型或拥有式缓存 |
| 正式结果 | 更新后的同一 state、新残差 H*D BF16、下一子层 pre H 个 FP32、current KV L 个 BF16，以及既有 CandidateIndexerOutput（selected 与 CandidatePool） |

attention 的投影后 hidden 只作 hc_post 的内部输入，不另设公开正式 hidden 输出；其值可按 §3 观测。current KV、选择/池及新双路行仍来自同次 normalized，数值含义不受残差回写改变，但交付必须等到整个子层成功。[官方][CPU]

共享前缀与发布材料的借用期沿 RATIO1_ATTENTION_RUNTIME §1，不复制源历史或取得下游所有权。Reindex 直接消费正式 pool；Reuse 可从正式 `selection.pool.position`、`visible_rows` 与 `selection.selected` 构造既有 Ratio1ReuseSelection，不复制/重算选择，不读取工作区，不伪造缺少 hidden 的旧 Full 结果来调用适配器，也不扩充旧适配 API。下游失败不回滚本入口已成功状态。[CPU]

## 2. 同次接线、数值域与提交

```text
next_pre, post, comb = hc_mixes(residual, params.hc)
collapsed           = hc_pre(residual, incoming_pre)
normalized          = rms_norm(collapsed, params.norm_weight)
next_state, full    = ratio1_full_step_uncommitted(normalized, position, state,
                                                params.attention)
residual_out        = hc_post(full.hidden, residual, post, comb)
commit(next_state, residual_out, next_pre, full.current_kv, full.selection)
```

上式 uncommitted 是逻辑阶段，不是新增公共 API：C++ 新行与 Full 结果留在既有 runtime 工作区，Python 下一不可变状态仅是局部值。hc_mixes、pre/post、RMSNorm 的顺序、BF16 落点及本次 pre 不回灌规则完整沿 [SWA_SUBLAYER §2](SWA_SUBLAYER.md#2-接线与数值域)；Full 的行可见性、同次 qr、检索、量化与窗口更新完整沿 [RATIO1_ATTENTION_RUNTIME §2](RATIO1_ATTENTION_RUNTIME.md#2-同次步进可见性与提交)。行生产与注意力必须实际消费同一 normalized，不以原始残差、collapsed、旧输入或 trace 替代。[官方][CPU]

collapsed→RMSNorm、normalized→Full、Full hidden→hc_post 均按后继有限输入域检查。Full 可合法产生的 hidden Inf/NaN 在本组合中属于运行失败，不改变旧 Full 成功域；最终残差沿 MHC 最终 BF16 域，可含 Inf、无成功 NaN，不增加末端全有限筛选。next_pre/current KV 沿各自成功域。[CPU]

全部外部预检与可失败求值完成后，才首次写任何正式状态、结果或观测；此后只有已预检且不会失败的复制、窗口移动、进度更新及定长返回/借用描述符构造。子层返回/抛出边界保证整体交付，不承诺并发观察原子性、跨层事务或历史回滚；不先调用会提交状态的 C++ 公共 runtime 再执行 hc_post，不以提交后撤销或第二遍重算代替暂存。[CPU]

## 3. Python 参照与最小观测

拟新增 `ref/ratio1_attention_sublayer.py`，提供冻结的 `Ratio1AttentionSublayerParams(hc, norm_weight_bf16, attention)`，其中 attention 为既有 Ratio1AttentionRuntimeParams；state 复用既有 Ratio1AttentionRuntimeState。[CPU]

```text
ratio1_attention_sublayer_step(residual_bf16, incoming_pre_bits, position,
                              state, params) -> Ratio1AttentionSublayerOutput
trace_ratio1_attention_sublayer_step(...) -> Ratio1AttentionSublayerTrace
```

Output 字段为 `state`、`residual_bf16`、`next_pre_bits`、`current_kv_bf16`、`selection`；state 为旧类型，selection 为旧 CandidateIndexerOutput，其余均为不可变原始位 tuple。Trace 只含 `output` 与三个长度 D 的 BF16 接缝：`collapsed_bf16`、`normalized_bf16`、`attention_hidden_bf16`。普通/trace 共核心，观测同次实际产物，不聚合旧 qr/检索/量化/mHC 内部 trace，不为观测重算，也不把观测当生产协议。[CPU]

先核对全部外部类型、形状、位置及精确长度，再取得残差、pre、hc/norm、全部 Full 参数与有效旧历史的不可变快照并完整校验，最后求值；不以占位 normalized、新行或 qr 调用旧入口代替预检。可在新模块复用旧私有元数据/参数/编码检查，仅补组合差异，不修改旧 oracle。求值可调用旧 runtime 的普通共核心，得到局部不可变下一状态与 Full 正式产物，再完成 hc_post；后段失败即不返回这些局部值。[CPU]

一维原始位、非 bool 整数、异常分类、调用方输入不变及自定义序列/并发修改排除沿 [RATIO1_ATTENTION_RUNTIME §3](RATIO1_ATTENTION_RUNTIME.md#3-python-参照与最小观测) 与 MHC §5；环境保证取组件交集，不外推 C++ 完整 MXCSR。私有小尺寸入口复用同一组合核心并保持组件约束交集，不扩大公共形状域。[CPU]

## 4. C++ 接口与整体交付

拟新增 `include/df/attn/ratio1_attention_sublayer.h`，归 `df_attn` / `df::attn`，依赖方向、编码与 sanitizer scope 沿旧 attention，不新增公共 stage/commit 或通用执行框架。描述符按值快照，state 按引用，借用载荷全调用期稳定有效。[CPU]

```cpp
struct Ratio1AttentionSublayerParams {
  df::core::HcParams hc;
  std::span<const std::uint16_t> norm_weight;
  Ratio1AttentionRuntimeParams attention;
};
struct Ratio1AttentionSublayerWorkspace {
  df::core::HcPreWorkspace pre;
  df::core::RmsNormWorkspace norm;
  df::core::HcPostWorkspace post;
  std::span<std::uint16_t> collapsed_bf16, normalized_bf16;
  Ratio1AttentionRuntimeWorkspace attention;
};
struct Ratio1AttentionSublayerBuffers {
  std::span<std::uint16_t> residual_bf16, current_kv_bf16;
  std::span<std::int32_t> selected, candidate_blocks;
};
struct Ratio1AttentionSublayerResult {
  std::array<std::uint32_t, df::core::kMhcCopies> next_pre_bits;
  std::span<const std::uint16_t> current_kv_bf16;
  CandidateIndexerOutput selection;
};
Ratio1AttentionSublayerResult ratio1_attention_sublayer_step(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre, std::uint32_t position,
    Ratio1AttentionRuntimeState& state, Ratio1AttentionSublayerParams params,
    Ratio1AttentionSublayerWorkspace work, Ratio1AttentionSublayerBuffers out);
```

### 4.1 容量、求值与末端提交

- pre/norm/post 容量沿 [MHC §6.1](MHC.md#61-接口与工作区)，维度 D；collapsed/normalized 各至少 D。state 与 work.attention 的本步容量沿 [RATIO1_ATTENTION_RUNTIME §4.1](RATIO1_ATTENTION_RUNTIME.md#41-容量与暂存)，不增一份 attention hidden/current KV 暂存：直接消费 `work.attention.staged` 的同次正式组件结果。[CPU]
- out 四字段分别至少 H*D、L、M、P；next_pre 按值返回。结果只借用 out 的 current KV/selected/块 ID 精确有效前缀，pool 的 p/N 沿旧发布规则，不借工作区。out 多余容量不写。[CPU]
- 仅提取必要私有联合预检、未提交 runtime 求值与无失败状态提交接缝，保持旧公共入口的完整行为。Full 沿既有“已提交前缀＋当步新行”视图求值，不复制完整历史；新行/四类 Full 暂存与其嵌套组件写区继续分离，不按阶段生命周期复用或放宽 exact-alias 限制。[CPU]
- hc_mixes 使用既有有界定长结果。最后调用既有 hc_post，将全部可失败计算留在其 FP32 工作区，复用其末端成功后向正式 residual 写出的保证，不新增最终 BF16 残差副本；此后只执行无失败的状态推进、current KV/选择/池/观测复制与返回，不再调用任何可能失败的组件。子层不公开尚未提交的阶段或为后续 Block 预建框架。[CPU]

### 4.2 联合预检、失败与环境

先快照 state 与全部描述符，完整检查固定形状、hc.dim、位置/有效前缀、容量、计数/字节/地址溢出及所有存储关系，再检查全部外部内容；包括晚执行参数与已提交索引行的重建有限性。尚未生成的 normalized、hidden、新行、post/comb 只预检元数据/存储，生成后按 §2 检查其后继输入域。全部外部检查通过前不求值或写调用方存储，不以初始残差或假数值代替未来输入做预检。[CPU]

state 对象与五份载荷的完整容量范围、out 四字段和观测的完整范围两两分离，且与全部外部只读材料分离；全部有效工作区写前缀（含嵌套及 staged）两两分离，并与上述完整保护范围及全部只读材料分离。只读材料可共享、精确相邻合法；state 有效前缀只允许本次先读、成功后按旧规则追加/滚动。未使用 state/out/观测尾部保持不变，工作区无效尾部沿旧角色规则，不承诺独立不变。[CPU]

异常类别沿 RATIO1_ATTENTION_RUNTIME §4.3 / MHC §6.2。外部拒绝时全部调用方存储不变；运行失败只允许有效工作区改变，state 对象/全部载荷、只读材料、out/观测完整范围不变，无部分返回值。修正失败原因后原状态与同输入重试须匹配无失败路径。[CPU]

私有 `detail::trace_ratio1_attention_sublayer_step` 与普通入口共核心，额外按值接收 §3 三个同名 BF16 span（各至少 D），纳入同一预检，整体成功后仅复制有效前缀。资源、认证预算与完整 MXCSR 保证沿 [RATIO1_ATTENTION_RUNTIME §4.3](RATIO1_ATTENTION_RUNTIME.md#43-失败观测与资源) 和 MHC §6.3～§6.4，并在新组合成功、外部拒绝、运行失败/耗尽分支独立验证；不作常量总内存或性能论断。[CPU]

## 5. layer.20 绑定与知识路由

`tools/ckpt_ratio1_attention_sublayer.py` 与测试专用 `df_ratio1_attention_sublayer_ckpt_exec` 提供本层组合验证入口。同快照 attention 原始名字、形状/dtype、有界读取与 wo_a 转换/完整独立核验沿 [RATIO1_ATTENTION_RUNTIME §5](RATIO1_ATTENTION_RUNTIME.md#5-layer20-绑定与知识路由)，不重复清单；只新增 `layers.20.hc_attn_{fn,base,scale}` 与 `layers.20.attn_norm.weight`，形状沿 MHC §1，磁盘/运行时 dtype 及解码沿 [SWA_SUBLAYER §5](SWA_SUBLAYER.md#5-固定层绑定与验证路由) 的规则替换层号，并与 MODEL §2.1 核对。记录实际存储 dtype，不把运行时 FP32 当作固定磁盘字节宽度，不静默接受其他 dtype。[CPU]

以分别记录的人工有限残差和显式非默认 pre 从规范空状态实际步进；上一正式 state 直接续步，残差/pre 不是省略的上游层或前一 token 输出。新入口负责全部状态更新，工具不代做；一次新组合参照供普通/trace 与多执行器共享，比较逐步完整有效状态、全部正式结果及 §3 三个接缝。成功结果的有限值、零符号及最终残差 Inf 均按位；无成功 NaN 分类例外。不执行 Reindex/Reuse 或 FFN，不拼接旧报告代替新组合求值。[CPU]

绑定、协议、身份及原始进程工件沿上述 runtime/attention 真实绑定规则，扩展到本页新增 hc/norm、残差/pre、参照/工具/执行器与实际依赖闭包。沿用有界读取和既有辅助，不复制整套验证器；缺材料、短读、转换/绑定/协议/执行器或身份故障非零退出、不 skip，私有合成形状不冒充完整形状正式证据。[CPU]

按 D0011，验收方法、增量成本及人工关口只归 P0064，取舍只归 D0056；实际交付后才向 [MODEL §4](MODEL.md#4-精确性链条) / [BUILD §7](BUILD.md#7-测试清单) 登记覆盖/入口。旧数值与借用契约不重述、不改写，本页不承担完整层或多层协调责任。[CPU]
