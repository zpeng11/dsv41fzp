# RATIO1_REUSE_ATTENTION_RUNTIME — 单序列 ratio-1 Reuse 主注意力跨步状态契约

本页是 [P0063](../plan/p0063-ratio1-reuse-attention-runtime-closure.md) 的新增状态、借用与提交契约，取舍及审议状态见 [D0055](../plan/decisions/d0055-ratio1-reuse-attention-runtime-state.md)，实施与验收只归 P/STATUS。**[官方]** 指 [RATIO1_REUSE_ATTENTION](RATIO1_REUSE_ATTENTION.md) 所引共享与本层注意力接线；**[CPU]** 指本项目显式状态与存储选择，不推定官方 GPU 逐位等价。模型常量、形状与 dtype 唯一沿 [MODEL](MODEL.md)，环境限 [BUILD §1](BUILD.md#1-支持环境) ENV-A；下述关系为规格，不是性能测量。旧算术、消费域及张量清单留原页，本页只写跨步差异。

## 1. 本层状态与只读借用

入口固定完整模型形状、ratio=1、Reuse、单序列单 token。D、L、W、K、C、p、h、N、M 沿 [RATIO1_REUSE_ATTENTION §1](RATIO1_REUSE_ATTENTION.md#1-材料正式选择与借用)；调用前令 `p=state.next_position`，要求 `position==p` 且 `0<=p<C`。本层已完成 attn_norm 的输入、参数及正式输出复用旧契约，不接收外部 Q/qr、层号或 shape 配置。[CPU]

状态仅含 `next_position` 与 `swa_bf16`。窗口有效前缀为 h*L 个有限 BF16，代表本层位置 `p-h..p-1` 的正式局部行，最老在前；只以本层本次正式 current KV 续接。规范空状态为 p=0、有效窗口为空，未使用容量不要求清零；终点 p=C 可保留，不能继续调用。不保存共享历史、池或选择，不新增初始化、导入、重置或截断 API。[CPU]

`Ratio1ReuseAttentionSharedHistory(main_packed, main_scales)` 仅拆出旧 History 的共享只读主行，精确长度与已含当前行 p 的 N 行裸槽语义沿旧 §1；本层窗口只由 state 提供。`selection` 复用 `Ratio1ReuseSelection`，来自同一步最近索引源的正式结果，经既有 `make_ratio1_reuse_selection` 适配；不传索引 K 或候选池，不重新选槽、发布选择或运行 Indexer。[官方][CPU]

调用方负责真实连续的本层状态、同层同套参数、共享主行与选择的同源性及同一步可见前缀；入口仅核可表达的位置、结构和编码关系，不认证来源或跨调用参数身份。共享前缀与选择载荷须在本调用期稳定，源状态/输出在全部消费者完成前保持稳定或另留稳定材料；不借源层窗口，不取 trace/工作区充当正式协议。入口不推进源状态；本层失败不撤销此前成功的 Full/Reindex，后继失败也不回滚本层，不建立跨调用事务、所有权或调度器。[CPU]

## 2. 同次步进与失败边界

```text
attention = ratio1_reuse_attention(input, p,
    history(state.swa_valid, shared.main_packed, shared.main_scales),
    selection, params)
commit(last_W_minus_1(state.swa_valid ++ [attention.current_kv]),
       attention.hidden, attention.current_kv, next_position=p+1)
```

上式是语义组合，不要求调用旧公开入口。投影、旋转、SWA 回写、候选映射及数值域完整沿 [RATIO1_REUSE_ATTENTION §2](RATIO1_REUSE_ATTENTION.md#2-同次接线与有界消费域)。仍只读取、校验和解码 selected 主行；未选主行不读取、不快照，完整共享前缀仍纳入只读地址角色。全部外部元数据、存储关系及实际消费内容完整预检后才求值，不用占位行或数值输入代替预检。[CPU]

全部可失败操作结束后才首次写正式 state 或 out，此后只允许预检过的无失败复制、窗口内部移动与位置更新；不先滚动再撤销，不重算代替暂存，不承诺并发观察原子性。成功后 `next_position=p+1`，窗口为最近 `min(p+1,W-1)` 行；hidden/current KV 语义及最终 hidden 合法 Inf/NaN 域不变。[CPU]

## 3. Python 编排参照

拟新增 `ref/ratio1_reuse_attention_runtime.py`，定义冻结类型 `Ratio1ReuseAttentionRuntimeState(next_position, swa_bf16)`、§1 的 SharedHistory 与 `Ratio1ReuseAttentionRuntimeOutput(state, attention)`；attention 为既有 `Ratio1ReuseAttentionOutput`，参数复用 `Ratio1ReuseAttentionParams`。正式载荷为不可变原始位 tuple，状态只含有效前缀。[CPU]

```text
ratio1_reuse_attention_step(input_bf16, position, state, shared, selection, params)
    -> Ratio1ReuseAttentionRuntimeOutput
```

先核新增类型/位置及全部外部元数据，再按旧 [§3](RATIO1_REUSE_ATTENTION.md#3-python-参照与最小观测) 快照/完整预检本层材料与选中主行，最后求值；新窗口由同次已验证的旧窗口快照与正式 current KV 构造，不在求值后重读外部可变序列。异常分类、输入不变、精确长度及 Python 环境保证沿旧契约；失败不返回部分状态。只复用既有标准库精确参照及必要私有预检/求值接缝，不修改旧 oracle、不复制算法。私有小尺寸共核心保留旧组件约束交集。[CPU]

新增责任可由正式 state 与 attention 输出观测，不新增 runtime trace；既有无状态 Reuse trace 不变，不从其 trace 取得生产输入。[CPU]

## 4. C++ 接口与本层提交

拟新增公共头 `include/df/attn/ratio1_reuse_attention_runtime.h`，归 df_attn、命名空间 df::attn，仅依赖既有 Reuse 消费公共头与标准库，不依赖 Full/Reindex runtime 类型。[CPU]

```cpp
struct Ratio1ReuseAttentionRuntimeState {
  std::uint32_t next_position;
  std::span<std::uint16_t> swa_bf16;
};
struct Ratio1ReuseAttentionSharedHistory {
  std::span<const std::uint8_t> main_packed, main_scales;
};
void ratio1_reuse_attention_step(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    Ratio1ReuseAttentionRuntimeState& state,
    Ratio1ReuseAttentionSharedHistory shared, Ratio1ReuseSelection selection,
    Ratio1ReuseAttentionParams params, Ratio1ReuseAttentionWorkspace work,
    std::span<std::uint16_t> hidden_out,
    std::span<std::uint16_t> current_kv_out);
```

- state 按引用，其余描述符按值快照，借用载荷全调用期稳定。state.swa_bf16 容量至少 `min(p+1,W-1)*L`，只读旧 h*L 前缀，成功只写新有效前缀；state 的 span 描述符与未使用容量尾部不变。out 至少 D/L，只写有效前缀。[CPU]
- 工作区复用旧 [§4](RATIO1_REUSE_ATTENTION.md#4-c-接口工作区与统一交付) 的本步 h/N/M 容量；现有 work.hidden_bf16/current_kv_bf16 保留同次求值结果到最终提交，不新增重复输出暂存或 RuntimeWorkspace。提取必要私有预检、范围枚举与未提交求值接缝，旧公开入口及 trace 语义不变；不能将这些工作区缓冲同时伪装成旧公开入口的正式输出以绕过别名规则。[CPU]
- 联合预检额外保护 state 对象与完整窗口容量；state 对象、完整窗口、两个正式 out 完整范围两两分离，并与全部外部只读材料分离。全部有效工作区写前缀两两分离，并与上述保护范围及完整外部只读范围分离。旧窗口是同次先读后提交的唯一新增状态角色；只读可共享、精确相邻合法、无效工作区尾部规则沿旧契约。[CPU]
- 外部拒绝全部调用方存储不变；运行失败仅有效工作区可变，state 对象及完整窗口、只读材料和 out 完整范围不变。修正原因且原借用材料稳定时，同状态同输入重试与无失败路径一致。异常分类、完整 MXCSR 保持、无动态分配/递归/随 N 增长存储、认证预算及 sanitizer scope 沿旧 §4；不新增 runtime trace。[CPU]

## 5. 三层真实绑定与知识路由

拟新增 `tools/ckpt_ratio1_reuse_attention_runtime.py` 与测试专用 `df_ratio1_reuse_attention_runtime_ckpt_exec`。layer.20/24/25 张量清单、有界读取、wo_a 转换/完整独立核验及比较规则完整沿 [RATIO1_REUSE_ATTENTION §5](RATIO1_REUSE_ATTENTION.md#5-layer20layer24layer25-真实绑定与知识路由)，不新增生产加载器。源层调用既有 ratio1_attention_step，索引消费者调用既有 reindex_attention_step，末层调用本页新入口。[CPU]

三条分别记录的可复现人工有限 BF16 输入序列，从三份规范空状态连续推进。每步 Full 提交含当前行的共享双路状态并发布正式池，Reindex 借池及精确共享前缀提交本层结果，其新正式选择经既有适配交给 Reuse；Reuse 借同一共享主前缀提交本层窗口及输出。工具不追加行、不代做任何窗口/位置更新，借用缓冲稳定到消费者完成。[CPU]

一次新编排参照供各配置执行器复用，比较三方逐步完整有效状态、正式结果和借用交接身份，不增加旧数值内部 trace。报告的输入/权重/转换载荷、实际依赖/二进制、原始流及身份门禁沿旧 §5，扩展至三份 runtime 状态；formal_clean、dirty=false 与运行窗口身份稳定要求不变。标记 sanitizer 子进程必须注入严格 ASAN/UBSAN 选项，父 Python 不因子进程而预载。缺材料、短读、绑定/协议/执行器、身份或模式缺失非零退出、不 skip；不以旧报告代替本项新运行。[CPU]

验收方法与阶段人工关口只归 P0063，理由只归 D0055；实际交付后才在 [MODEL §4](MODEL.md#4-精确性链条) 登记覆盖/限制、[BUILD §7](BUILD.md#7-测试清单) 登记复现入口。固定三层仅作 runtime 交接切片，三条人工输入不是跨层连续 hidden 或真实模型激活。[CPU]
