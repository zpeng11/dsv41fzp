# REINDEX_ATTENTION_RUNTIME — 单序列 ratio-1 Reindex 主注意力跨步状态契约

本页是 [P0062](../plan/p0062-reindex-attention-runtime-closure.md) 的唯一新增状态、借用与提交契约，取舍及审议状态见 [D0054](../plan/decisions/d0054-reindex-attention-runtime-state.md)，实施与验收只归 P/STATUS。**[官方]** 指 [REINDEX_ATTENTION](REINDEX_ATTENTION.md) 所引共享与本层注意力接线；**[CPU]** 指本项目显式状态和存储选择，不推定官方 GPU 逐位等价。模型常量、形状与 dtype 沿该页引用的 [MODEL](MODEL.md)，环境限 [BUILD §1](BUILD.md#1-支持环境) ENV-A；下述关系为规格，不是性能测量。既有数值、池结构、消费域及张量清单均留原页，本页只写跨步差异。

## 1. 本层状态、共享材料与正式结果

入口固定完整模型形状、ratio=1、Reindex、单序列单 token。D、R、L、W、K、C、p、N、h、M 及池槽数 U 沿 [REINDEX_ATTENTION §1](REINDEX_ATTENTION.md#1-材料来源与正式结果)。调用前令 `p=state.next_position`，要求 `position==p` 且 `0<=p<C`；本层已完成 attn_norm 的输入、参数及正式结果复用该页，不接收外部 Q/qr、预选槽、层号或 shape 配置。[CPU]

状态只含 `next_position` 与 `swa_bf16`：后者有效前缀为 h*L 个有限 BF16，代表本层位置 `p-h..p-1` 的正式局部行，最老在前。规范空状态为 p=0、有效窗口为空，未使用容量不要求清零；终点 p=C 可保留，不能继续调用。不另存行数、共享历史、池或上步选择，不提供初始化、导入、重置或截断 API。[CPU]

`ReindexAttentionSharedHistory(main_packed, main_scales, index)` 仅拆出旧 History 的三项共享只读材料，字段类型、精确长度与已含当前行 p 的同槽 N 行语义沿 REINDEX_ATTENTION §1；index 仍为 FullIndexerHistory。CandidatePool 来自源层同一步正式结果。本层窗口由 state 提供，不在共享描述符中重复传入。调用方负责同层/同套参数的真实连续本层状态、共享双路同源性及源池身份；入口仅核可表达的结构、位置和编码关系，不认证来源或跨调用参数身份。[官方][CPU]

成功结果为新本层状态及既有 `ReindexAttentionOutput` / `ReindexAttentionResult`，不造新选择类型或重新发布池：next_position=p+1，窗口为最近 `min(p+1,W-1)` 行，仅追加本次正式 current KV；hidden/current KV/selection 的语义、元数据和借用沿旧契约。正式结果仍可直接供既有 `make_ratio1_reuse_selection` 适配，本页不承担 Reuse 执行。[CPU]

共享前缀和源池在本调用期稳定，借用的正式选择在其消费者结束前稳定；沿 [RATIO1_ATTENTION_RUNTIME §1](RATIO1_ATTENTION_RUNTIME.md#1-输入状态与正式结果) 保留源状态/输出的稳定期。不得借源层窗口、取 trace/工作区或手造替代正式材料。入口不推进源状态；本层失败不撤销此前成功的源层，后继失败也不撤销本层已提交状态，不建立跨调用事务、所有权或调度器。[CPU]

## 2. 同次步进与失败边界

```text
attention = reindex_attention(input, p,
    history(state.swa_valid, shared.main_packed, shared.main_scales, shared.index),
    source_pool, params)
commit(last_W_minus_1(state.swa_valid ++ [attention.current_kv]),
       attention.hidden, attention.current_kv, attention.selection,
       next_position=p+1)
```

同次投影/qr、池内重检索、候选映射及数值失败域全部沿 [REINDEX_ATTENTION §2](REINDEX_ATTENTION.md#2-同次接线与有界消费域)。新增 runtime 不生产共享行、不拼接虚拟当前行、不消费源层 selected；仍只在池内校验两路内容、只解码最终选中主行，池外载荷不读取、校验、快照或复制。全部外部元数据、存储关系及本层窗口/输入/参数/池内内容完整预检后才求值；不能用占位 qr 或伪造新行代替预检。[官方][CPU]

全部可失败操作结束后才首次写正式 state、out 或观测，之后只允许预检过的无失败复制、窗口内部移动、进度更新及结果描述符构造；不先滚动窗口后撤销、不以第二遍重算代替暂存，不承诺并发观察原子性。成功 current KV 的有限域及最终 hidden 合法 Inf/NaN 域不变。[CPU]

## 3. Python 参照与最小观测

Python 参照 `ref/reindex_attention_runtime.py` 定义冻结类型 `ReindexAttentionRuntimeState(next_position, swa_bf16)`、§1 的 `ReindexAttentionSharedHistory` 和 `ReindexAttentionRuntimeOutput(state, attention)`。状态只含有效前缀，正式载荷为不可变原始位 tuple；params、attention 分别复用既有 ReindexAttentionParams、ReindexAttentionOutput，不另包一层参数类型。[CPU]

```text
reindex_attention_step(input_bf16, position, state, shared, pool, params)
    -> ReindexAttentionRuntimeOutput
trace_reindex_attention_step(...) -> ReindexAttentionRuntimeTrace
```

普通/trace 共核心，trace 只含 output 与同次实际供检索消费的 qr_bf16，编码/长度沿 [REINDEX_ATTENTION §3](REINDEX_ATTENTION.md#3-python-参照与最小观测)；不重复状态/选择、不聚合旧完整 trace、不为观测重算。类型、非 bool 整数、精确长度、快照/异常分类和环境保证沿该节，先核新增状态类型/位置及全部外部元数据，再快照/校验输入、本层有效窗口、参数、池与池内载荷，最后求值。共享历史不全量 tuple/切片，继续保留全局槽映射；失败不返回部分状态、结果或 trace，输入不变。[CPU]

只组合既有标准库精确参照与必要私有校验/求值接缝，不修改旧 oracle、不从旧 trace 取得生产输入。私有小尺寸共核心保持旧模型选择/候选块、量化分组、固定 RoPE 及实际组件约束交集，不由小尺寸证据推定完整形状正式交付。[CPU]

## 4. C++ 接口、存储与提交

公共头 `include/df/attn/reindex_attention_runtime.h` 归 df_attn、命名空间 df::attn，依赖既有 Reindex 公共头，不依赖 Full runtime 状态类型。编码、构建和 core sanitizer scope 沿 [REINDEX_ATTENTION §4](REINDEX_ATTENTION.md#4-c-接口工作区与统一交付)。[CPU]

```cpp
struct ReindexAttentionRuntimeState {
  std::uint32_t next_position;
  std::span<std::uint16_t> swa_bf16;
};
struct ReindexAttentionSharedHistory {
  std::span<const std::uint8_t> main_packed, main_scales;
  FullIndexerHistory index;
};
struct ReindexAttentionRuntimeWorkspace {
  ReindexAttentionWorkspace attention;
  ReindexAttentionBuffers staged;
};
ReindexAttentionResult reindex_attention_step(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    ReindexAttentionRuntimeState& state, ReindexAttentionSharedHistory shared,
    CandidatePool pool, ReindexAttentionParams params,
    ReindexAttentionRuntimeWorkspace work, ReindexAttentionBuffers out);
```

- state 按引用，其余描述符按值快照，借用载荷全调用期稳定。state.swa_bf16 容量至少 `min(p+1,W-1)*L`，只读取旧 h*L 前缀，成功只写新有效前缀，span 描述符及其余容量尾部不变；state 对象本身纳入保护。shared 的只读长度精确取旧契约 N 行，不传源容量尾部。[CPU]
- work.attention 沿旧工作区的本步 h/N/U/M 容量；work.staged 与 out 各沿旧 ReindexAttentionBuffers 的 D/L/M 容量。旧结果先落 staged，所有可失败操作后再提交；staged 与嵌套内部暂存、out 及其他有效写区分离，不按阶段复用。返回值仅精确借用 out 有效前缀，不指向 staged、观测或状态窗口。[CPU]
- 联合预检沿旧 §4，额外纳入 state 对象、完整窗口容量、staged 与正式 out/观测。state 对象、完整窗口及 out/观测完整范围两两分离，并与全部外部只读材料分离；所有有效工作区写前缀两两分离，且与上述保护范围及完整外部只读范围分离。共享只读材料可重叠，精确相邻合法；池外历史仍是只读存储角色，不可借作写区。工作区无效尾部规则沿旧契约，不要求读取或清零 state 未使用容量。[CPU]
- 异常分类、无动态分配/递归/随 N 增长存储或完整历史副本、认证预算和完整 MXCSR 保持沿旧 §4。外部拒绝全部调用方存储不变；运行失败仅有效工作区可变，state 对象及完整窗口、外部只读材料、out/观测完整范围不变，不返回部分描述符。修正原因且原借用材料稳定时，同状态同输入重试与无失败路径一致；仅保证本次返回/抛出边界，不回滚上游。[CPU]
- 私有 `detail::trace_reindex_attention_step` 与普通入口共核心，额外按值接收 qr 观测 span，容量至少 R，纳入上述联合预检且仅成功后复制同次值。不复制数值核心；只提取旧 Reindex 必要私有预检/范围枚举/求值接缝，旧公开快照入口及池内消费域不变。[CPU]

## 5. layer.20→layer.24 绑定与知识路由

`tools/ckpt_reindex_attention_runtime.py` 与测试专用 `df_reindex_attention_runtime_ckpt_exec` 提供上述绑定。checkpoint 两层名字、形状/dtype、有界读取区间及 wo_a 转换/独立核验完整沿 [REINDEX_ATTENTION §5](REINDEX_ATTENTION.md#5-layer20layer24-真实绑定与知识路由)，不复制清单或新增生产加载器；源层实际调用既有 ratio1_attention_step，消费层调用新 reindex_attention_step。[CPU]

两条分别记录的可复现人工有限 BF16 输入序列从各自规范空状态连续推进；Full runtime 提交含当前行的双路状态并发布正式池，Reindex runtime 借用精确共享前缀/正式池并提交自己的窗口与结果。工具不追加双路行、不代做任一窗口更新；共享材料在消费结束前稳定。一次新编排参照供普通/trace 与多执行器复用，比较双方逐步完整有效状态、正式结果、交接身份及 §3 最小观测；数值比较规则沿旧 §5。两层输入不解释为连续 hidden 前向或真实模型激活。[CPU]

报告和故障门禁沿旧 §5，扩展至双方 runtime 状态/容量、实际依赖闭包及逐步借用/提交身份。正式证据须完整模型形状、formal_clean、dirty=false、运行窗口身份稳定；缺材料、短读、转换、绑定/协议/执行器或身份故障非零退出、不 skip，不以旧报告或手造产物替代新运行。[CPU]

验收方法、错误检出、增量成本与阶段人工关口只归 P0062；理由只归 D0054。实际交付后才在 [MODEL §4](MODEL.md#4-精确性链条) / [BUILD §7](BUILD.md#7-测试清单) 登记覆盖/入口，状态只归 STATUS。本页仅承担 Reindex 单层跨步责任，不承担 Reuse runtime、三模式协调器、共享所有权或完整层。[CPU]
