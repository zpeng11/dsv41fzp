# RATIO1_REUSE_ATTENTION_SUBLAYER — 单序列 ratio-1 Reuse 残差子层差异契约

本页是 [P0066](../plan/p0066-ratio1-reuse-attention-sublayer-closure.md) 的新增组合契约，取舍及审议状态见 [D0058](../plan/decisions/d0058-ratio1-reuse-attention-sublayer-commit.md)，实施与验收只归 P/STATUS。**[官方]** 指 [RATIO1_REUSE_ATTENTION](RATIO1_REUSE_ATTENTION.md) 所引 Reuse 消费与 [RATIO1_ATTENTION_SUBLAYER](RATIO1_ATTENTION_SUBLAYER.md) 所引 Single-Pass 残差接线；**[CPU]** 指本项目组合与存储选择，不推定官方 GPU 逐位等价。模型常量、层映射与 dtype 只沿 [MODEL §1、§2](MODEL.md)，环境限 [BUILD §1](BUILD.md#1-支持环境) ENV-A；下述关系为规格，不是性能测量。

## 1. 继承边界与正式结果

入口固定完整模型形状、单序列单 token、ratio-1 Reuse，不接收层号或任意 shape。H/D 沿 [MHC §1](MHC.md#1-接口与输入)，L/W/C 及本步 p/h/N/M 沿 [RATIO1_REUSE_ATTENTION_RUNTIME §1](RATIO1_REUSE_ATTENTION_RUNTIME.md#1-本层状态与只读借用)。本页只增加残差包装：[CPU]

| 材料或结果 | 本入口差异 |
| --- | --- |
| 残差、显式 incoming_pre、hc 与 attn_norm 参数 | 沿 [RATIO1_ATTENTION_SUBLAYER §1](RATIO1_ATTENTION_SUBLAYER.md#1-继承边界与正式结果) 的残差/pre 编码与 hc/norm 角色，不继承 Full 状态或索引材料 |
| position、state、shared、selection、Attention 参数 | 沿 Reuse runtime §1；state 仍为 Ratio1ReuseAttentionRuntimeState，只有本层进度与 SWA 窗口；shared/selection 为同一步正式只读借用，参数仍为 Ratio1ReuseAttentionParams |
| 正式结果 | 更新后的同一 state、新残差 H*D BF16、下一子层 pre H 个 FP32 与本层 current KV L 个 BF16；无选择、候选池或正式 hidden 输出 |

本入口不生产共享主行、不运行 Indexer、不重新选槽或发布选择。借用期限、来源责任与本层失败不回滚已成功上游的规则沿 Reuse runtime §1；只把本层交付延后到整个残差子层成功。直接 Full 来源沿 [RATIO1_REUSE_ATTENTION §1](RATIO1_REUSE_ATTENTION.md#1-材料正式选择与借用) 的既有正式结果适配；子层/Block 来源沿 Full 子层 §1 的字段构造，不伪造旧 Full 结果、不扩充旧适配 API。[CPU]

## 2. 同次接线与提交边界

```text
next_pre, post, comb = hc_mixes(residual, params.hc)
collapsed           = hc_pre(residual, incoming_pre)
normalized          = rms_norm(collapsed, params.norm_weight)
next_state, reuse   = ratio1_reuse_step_uncommitted(normalized, position,
                                                   state, shared, selection,
                                                   params.attention)
residual_out        = hc_post(reuse.hidden, residual, post, comb)
commit(next_state, residual_out, next_pre, reuse.current_kv)
```

uncommitted/commit 是逻辑阶段，不是新增公共 API。Single-Pass 顺序、原残差回写、BF16 落点及本次 pre 不回灌沿 [RATIO1_ATTENTION_SUBLAYER §2](RATIO1_ATTENTION_SUBLAYER.md#2-同次接线数值域与提交)；仅将 Full 步换成既有 Reuse 步。Reuse 的本层 Q/KV 投影须实际消费同次 normalized；局部窗口仅由本层正式 current KV 续接，不能借源层窗口或以共享主行替代。[官方][CPU]

collapsed、normalized 和 reuse.hidden 按各自后继有限输入域检查；旧 Reuse 可合法产生的 hidden Inf/NaN 在本组合中为运行失败，不改变旧入口成功域。最终残差、next_pre/current KV 的合法域沿 Full 子层 §2，不新增末端全有限筛选。[CPU]

全部外部预检与可失败求值结束前，不写任何正式 state、out 或观测。C++ 复用 hc_post 成功后写正式残差的保证；此后只执行已预检、无失败的本层窗口滚动/追加、位置与 current KV/观测交付及定长返回。不先调用会提交状态的公共 runtime 再执行 hc_post，不复制完整历史、提前提交后撤销或二次重算；此为返回/抛出边界的整体交付，不建立跨层事务或并发观察原子性。[CPU]

## 3. Python 组合参照

新增 `ref/ratio1_reuse_attention_sublayer.py`，冻结参数记录 `Ratio1ReuseAttentionSublayerParams(hc, norm_weight_bf16, attention)`；attention/state/shared/selection 分别复用 Reuse runtime 的既有类型。[CPU]

```text
ratio1_reuse_attention_sublayer_step(residual_bf16, incoming_pre_bits, position,
                                   state, shared, selection, params)
    -> Ratio1ReuseAttentionSublayerOutput
trace_ratio1_reuse_attention_sublayer_step(...) -> Ratio1ReuseAttentionSublayerTrace
```

不可变 Output 含 `state`、`residual_bf16`、`next_pre_bits`、`current_kv_bf16`；编码沿 §1。Trace 只含 output 与同次 `collapsed_bf16`、`normalized_bf16`、`attention_hidden_bf16` 三个 D 长 BF16 接缝。普通/trace 共核心，实际调用已审普通组件，不聚合旧内部 trace、不重算观测或将其用作生产协议。[CPU]

类型/元数据先检，再快照并完整预检全部外部材料，最后求值；外部材料包括残差/pre、hc/norm、本层有效窗口、全部 Reuse 参数与 selection。共享主行快照严格限 selected 载荷，不全量 tuple/切片历史，未选中主行不读取或校验，沿 [RATIO1_REUSE_ATTENTION §2～§3](RATIO1_REUSE_ATTENTION.md)。生成的 normalized/hidden/post/comb 只提前检查元数据，生成后按后继域检查，不用占位数值代替预检。下一不可变 state 保持局部，hc_post 失败不返回部分结果。[CPU]

精确长度、异常分类、输入不变与环境保证取 Reuse runtime §3 和 Full 子层 §3 的交集；只复用既有标准库精确参照及必要私有检查，不修改旧 oracle。私有小尺寸共核心保持组件约束交集，不扩大公开 shape 域。[CPU]

## 4. C++ 接口与整体交付

拟新增 `include/df/attn/ratio1_reuse_attention_sublayer.h`，归 `df_attn` / `df::attn`；依赖方向、构建与 sanitizer scope 沿 Reuse runtime §4，不依赖 Full/Reindex 生产者类型。[CPU]

```cpp
struct Ratio1ReuseAttentionSublayerParams {
  df::core::HcParams hc;
  std::span<const std::uint16_t> norm_weight;
  Ratio1ReuseAttentionParams attention;
};
struct Ratio1ReuseAttentionSublayerWorkspace {
  df::core::HcPreWorkspace pre;
  df::core::RmsNormWorkspace norm;
  df::core::HcPostWorkspace post;
  std::span<std::uint16_t> collapsed_bf16, normalized_bf16;
  Ratio1ReuseAttentionWorkspace attention;
};
struct Ratio1ReuseAttentionSublayerBuffers {
  std::span<std::uint16_t> residual_bf16, current_kv_bf16;
};
struct Ratio1ReuseAttentionSublayerResult {
  std::array<std::uint32_t, df::core::kMhcCopies> next_pre_bits;
  std::span<const std::uint16_t> current_kv_bf16;
};
Ratio1ReuseAttentionSublayerResult ratio1_reuse_attention_sublayer_step(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre, std::uint32_t position,
    Ratio1ReuseAttentionRuntimeState& state,
    Ratio1ReuseAttentionSharedHistory shared, Ratio1ReuseSelection selection,
    Ratio1ReuseAttentionSublayerParams params,
    Ratio1ReuseAttentionSublayerWorkspace work,
    Ratio1ReuseAttentionSublayerBuffers out);
```

- **容量与暂存**：pre/norm/post 沿 [MHC §6.1](MHC.md#61-接口与工作区)，collapsed/normalized 各至少 D；state/work.attention 容量沿 [Reuse runtime §4](RATIO1_REUSE_ATTENTION_RUNTIME.md#4-c-接口与本层提交)。直接消费 work.attention 中同次 hidden/current KV，hc_mixes 使用既有定长结果，不新增重复暂存、最终残差副本或 RuntimeWorkspace。out 两字段至少 H*D/L，只写有效前缀；next_pre 按值返回，current KV 结果只借 out 精确有效前缀，不借工作区。state span 描述符与未使用容量尾部沿旧规则不变。[CPU]
- **联合预检**：state 按引用，其余描述符按值快照，载荷全调用期稳定。先核形状、hc.dim、位置/有效前缀、容量、计数/字节/地址溢出和全部存储关系，再检全部外部内容。新增 residual/incoming_pre/hc/norm 为外部只读角色；shared 的完整主前缀和 selection.selected 也纳入只读地址范围，但只有 selected 主行内容进入预检。normalized 与后继中间值是内部生成角色，只提前检元数据/存储，不误当外部载荷读取或借旧公开输出别名绕过分离规则。[CPU]
- **范围分离**：保护 Reuse state 对象、完整本层窗口、out 和观测完整范围；它们两两分离且与全部外部只读材料分离，所有有效工作区写前缀彼此分离并与上述保护/只读范围分离。只读可共享、精确相邻合法；state 窗口的同次先读后提交、工作区无效尾部规则沿旧 runtime，不按阶段生命周期复用写区。仅提取必要私有联合预检、未提交求值及无失败状态提交接缝，旧公开入口保持原行为。[CPU]
- **失败、观测与环境**：异常、外部拒绝全存储不变、运行失败仅有效工作区可变、原状态/同输入重试及资源/认证预算/完整 MXCSR 保证，取 Reuse runtime §4 与 [Full 子层 §4.2](RATIO1_ATTENTION_SUBLAYER.md#42-联合预检失败与环境) 的交集，保护扩至本页全部正式结果和观测，不返回部分 pre。私有 `detail::trace_ratio1_reuse_attention_sublayer_step` 与普通入口共核心，额外按值接收 §3 三个同名 span（各至少 D），整体成功后才复制有效前缀；不改旧 runtime trace 或预算，不作常量总内存或性能论断。[CPU]

## 5. layer.20→layer.21 真实绑定与知识路由

拟新增 `tools/ckpt_ratio1_reuse_attention_sublayer.py` 与测试专用 `df_ratio1_reuse_attention_sublayer_ckpt_exec`。同快照 layer.20 Full runtime 的绑定沿 [RATIO1_ATTENTION_RUNTIME §5](RATIO1_ATTENTION_RUNTIME.md#5-layer20-绑定与知识路由)；消费层张量沿 [RATIO1_REUSE_ATTENTION §5](RATIO1_REUSE_ATTENTION.md#5-layer20layer24layer25-真实绑定与知识路由) 的 Reuse 部分，将 `layers.25.attn` 替换为 `layers.21.attn`，不绑定或执行 layer.24 Reindex。只新增 `layers.21.hc_attn_{fn,base,scale}` 和 `layers.21.attn_norm.weight`；hc/norm 解码沿 [Full 子层 §5](RATIO1_ATTENTION_SUBLAYER.md#5-layer20-绑定与知识路由)。实际层身份、名字/dtype/shape、载荷区间、有界读取与各层 wo_a 转换/完整独立核验沿上述规则，不能仅改显示层号复用其他层载荷；不新增生产加载器或 pack。[CPU]

两份规范空状态以分别记录的人工输入推进：layer.20 实际调用既有 `ratio1_attention_step`，其正式结果经既有适配交给本层；shared 借其已提交、含当步行的精确主前缀。layer.21 以人工残差/显式 pre 调用本页新入口；双方各自只续上一正式 state，工具不代做状态更新，源材料稳定到消费者完成。两层输入不解释为连续 hidden，前步残差不回灌为下一 token 输入，也不证明 CED 编码器投影来源或真实模型激活。[CPU]

真实验收按新增责任分层：Full 源端以明确获审、哈希锁定的完整逐步记录继承 Python 数值证据，核同快照、形状、实际输入、源权重载荷及相关参照依赖身份；C++ 仍逐步实际调用 Full，并按位核对继承的完整有效 state、正式结果与选择/池。本层以同一源记录交接材料和真实 layer.21 权重实际求值一次新子层参照，供普通/trace 和必要执行器共享，比较本层完整有效 state、正式结果、交接身份及 §3 三个新接缝；本层有限值、零符号和合法最终 Inf 按位，无成功 NaN 例外。不重新求值已审 Full Python 全链，不以当前 C++ 自产结果作上级；缺源记录或身份不符非零退出。源 wo_a 重新转换时可按匹配的原始权重与已审完整独立核验摘要继承转换核验，本层 wo_a 仍独立核验。协议、原始工件和身份边界沿旧规则，扩展至继承报告及本页实际依赖；不拼旧报告冒称本层新求值，不建缓存/续跑框架。[CPU]

验收方法、成本与人工关口只归 P0066，理由只归 D0058；实际交付后才在 [MODEL §4](MODEL.md#4-精确性链条) 登记覆盖/限制、[BUILD §7](BUILD.md#7-测试清单) 登记复现入口。[CPU]
