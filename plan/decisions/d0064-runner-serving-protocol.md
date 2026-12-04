---
id: D0064
title: 常驻模型运行器 IPC、确定性采样与最小 OpenAI 兼容服务协议
status: superseded
created: 2026-12-02
updated: 2026-12-03
replaces: []
superseded-by: [D0065]
---

## 背景与问题

截至 0.1.86，全主干模型运行器 `df_model_run`（`src/program/model_runner.{h,cpp}`）仅支持一次性 CLI：每次调用须重新执行模型加载（ENV-A 实测约 41.4–41.7 s，含 `ModelArtifact` 18.2 s、`EngramLookup` 1.5 ms、`ModelSession` 23.2 s，见 P0085 基线记录），且只执行固定 `--generate N` 步贪心回喂，遇 EOS（token `1`）不早停，无随机采样与流式输出。同期 P0086 已在 `tools/text_codec.py` 完成 chat、推理与 DSML 工具调用编解码，`serve/` 目录仍为空。

为在零数值核改动前提下打通交互式推理、多轮工具调用评测与监控闭环，需确定常驻运行器进程间协议、采样与早停边界、`serve/` HTTP/SSE 服务边界，以及面向后续路由/Engram trace 导出与离线 `pack` 加载器的非破坏扩展接缝。

## 决策驱动

- **零数值路径扰动**：不修改 `src/quant/`、`src/core/`、`src/attn/`、`src/block/` 算术路径；默认贪心路径必须与既有 `df_model_run` 逐位一致，且不触发真实权重 Python 参照门禁（D0061）。
- **与并行工作树零文件冲突**：P0088 文件所有权限定在 `src/program/`、`serve/`、`tools/text_generate.py` 及对应测试，不触碰 W1（`src/platform/`、`src/quant/`、`src/attn/`、`src/block/`）与 W3（`plan/decisions/d0062*`、`bench/prompts/`、`tests/` golden 拆分）。
- **零新增外部依赖**：C++ 侧在 `src/program/` 内使用自持轻量 JSON 编解码与确定性 PRNG；Python `serve/` 仅依赖标准库与已锁定的 `tokenizers==0.22.1`（经 `tools/text_codec.py` 复用）。
- **向后兼容**：既有一次性 CLI、stdout 步协议、`--logits`、`--metrics`（`df_model_run.metrics/1`）与 `tools/ckpt_specs/model_runner.py` 保持不变。

## 备选方案

- **C++ 内嵌 HTTP 服务器**：在 `src/program/` 直接实现 HTTP/SSE 与 tokenizer/DSML 解析，需引入外部网络库或在 C++ 复制 `tools/text_codec.py` 逻辑，维护成本高，否决。
- **Python ctypes/pybind 进程内绑定**：将 `ModelArtifact` 与 `ModelSession` 暴露为 Python 扩展，增加构建矩阵、ABI 边界与 sanitizer 预载耦合，否决。
- **独立二进制 `df_model_serve`**：复制 `model_runner.h` 工厂与指标逻辑，与小尺寸测试执行器 `df_model_runner_exec` 形成双轨漂移，否决。
- **采纳**：在现有共享模板 `df::program::detail::run_main<Factory>` 上增加 `--serve-stdio` 常驻 NDJSON IPC 模式与后置采样/早停层；`serve/` 以纯标准库 HTTP/SSE 进程管理单个常驻运行器并复用 `tools/text_codec.py`。

## 结论

2026-12-02 启动关口获批（会话重置采用选项 A 不改 `src/block/`、`/v1/chat/completions` 默认采样按 [MODEL §5](../../docs/MODEL.md#5-采样建议官方) 设 `temperature=1.0, top_p=0.95`、离线 `pack` 延后）。核心边界与契约：

1. **常驻运行器 IPC 协议（`df_model_run.stdio/1`）**：
   - 入口：`df_model_run --serve-stdio --checkpoint DIR --engram-tables FILE --capacity N`，与一次性参数（`--tokens`/`--generate`/`--logits`/`--metrics`）互斥；小尺寸测试执行器 `df_model_runner_exec` 自动共享完全一致的协议与状态机。
   - 帧格式：stdin/stdout 采用 UTF-8 换行分隔 JSON（NDJSON），每行即时 flush；stderr 仅输出进程级致命诊断，不混入协议流。
   - 启动握手：进程完成一次 `ModelArtifact`、`EngramLookup` 与初始 `ModelSession` 构造后，输出单行 `{"type":"ready","protocol":"df_model_run.stdio/1","engine_version":...,"git_sha":...,"dirty":...,"vocabulary":V,"capacity":N,"load":{...},"capabilities":{...}}`（版本元数据经 `df_use_version_info` 注入）。
   - 指令集：每条请求携带调用方 `id` 与 `op`：
     - `ping` → 返回 `pong`（`position`、`capacity`、`session_valid`、`peak_rss_kib`），供 `/health` 探活。
     - `reset`（可选 `capacity`）→ 重置会话至位置 0，返回 `ok` 与 `reset_seconds`。
     - `generate`（`tokens`、`max_new_tokens`、`reset` 默认 `true`、可选 `capacity`/`sampling`/`stop_token_ids`/`include_prompt_steps`/`profile`/`extensions`）→ 逐步输出 `type:"token"` 事件（含 `input_token_id`、`output_token_id`、`greedy_token`、`sampled`、`is_stop` 及分项耗时），终态输出 `type:"done"`（含 `finish_reason` 为 `"stop"|"length"|"capacity"|"cancelled"` 与汇总 `metrics`）。
     - `cancel` → 在相邻生成步之间通过非阻塞 stdin 轮询（`poll(POLLIN, 0)`）检出，安全中止当前生成并返回 `finish_reason:"cancelled"`，会话保持有效；非活动 `id` 幂等返回 `ok`。
     - `shutdown`（或 stdin EOF）→ 输出 `bye` 并以退出码 0 正常退出。
   - 会话生命周期与加载分摊：进程常驻持有不可变 `ModelArtifact`（消除后续请求约 18.2 s 加载）。`reset:false` 续跑直接复用活 `ModelSession` 与 `EngramLookup`（0 s 初始化，完整分摊约 41.5 s）。`reset:true` 通过运行器内部 `reset_session()` 隔离：本阶段严守零 `src/block/` 修改边界，经由 `ModelArtifact` 重建 `EngramLookup`（~1.5 ms）与 `ModelSession`；后续若在 `ModelSession` 增加就地 `reset()`（跳过已验证权重重扫），仅需替换该内部 helper 即可将独立请求重置降至毫秒级，协议零变更。
   - 错误隔离：输入/参数/容量错误在改动会话前拒绝并返回 `type:"error"`，进程与会话保持可用；运行期 `ModelSession::step` 抛错使 `session_valid:false` 时返回 `error` 而不退出进程，后续 `reset` 即可恢复。

2. **确定性采样与早停边界（`src/program/sampler.h`）**：
   - 采样仅消费 `ModelSession::step()` 返回的 `logits_bits`（FP32 位模式）与 `greedy_token`，位于 `src/program/`，不触碰模型计算与 KV 状态。
   - **贪心快路径**：`temperature == 0.0`（或 `top_k == 1`）直接返回 `result.greedy_token`，不执行任何浮点运算，与既有 `df_model_run` 逐位一致。
   - **随机采样路径（`temperature > 0.0`）**：校验 `temperature` 有限且 `> 0`、`top_p ∈ (0, 1]`、`top_k ≥ 0`（`0` 表示全词表）、`seed` 为 `uint64`。将 logits 精确拓宽至 FP64 除以 `temperature`，按降序分数、同分升序 `token_id` 排序（与 `run_model_finish` 同分规则一致），依次应用 `top_k` 截断、数值稳定 softmax、包含跨越点的 `top_p` 核截断（至少保留 top-1），使用自持 `SplitMix64` PRNG 映射至 `[0, 1)`（`(u64 >> 11) * 2^-53`）确定性抽样。同一输入与种子在 Debug/Release/ASan 与 Python 对照实现间逐 token 一致。
   - **早停规则**：C++ 侧检查 `stop_token_ids`（`serve/` 从加载的 tokenizer 自动解析 `EOS_TOKEN` 即 id `1`），命中即标记 `is_stop:true` 并终止循环，不再将 EOS 回喂前向（消除 P0083 实测中 EOS 后多余前向步）；OpenAI 文本 `stop` 序列（最多 4 条非空串）在 `serve/` 解码缓冲窗口内截断并立即发送 `cancel`。
   - **一次性 CLI 扩展**：`df_model_run` 可选接受 `--stop-token-id`、`--temperature`、`--top-p`、`--top-k`、`--seed`，默认全部关闭/贪心，保持既有行为逐位不变。

3. **`serve/` 最小 OpenAI 兼容服务与监控边界**：
   - 运行栈：纯 Python 3.12 标准库 `ThreadingHTTPServer` + 单一常驻 `df_model_run --serve-stdio` 子进程 + 复用 `tools/text_codec.py`（只读调用，不改 codec）。
   - 并发模型：HTTP 线程分离服务与推理——`/health`、`/metrics`、`/v1/models` 始终无阻塞即时响应；`/v1/chat/completions` 经单一推理锁串行入队并设 `--max-queue` 上限，队满返回 HTTP 429 OpenAI 错误 JSON。
   - 接口契约：
     - `POST /v1/chat/completions`：支持非流式与 SSE 流式（`data: ...` + `data: [DONE]`）、`messages`、`tools`、`thinking_mode`、`reasoning_effort`、`max_tokens`/`max_completion_tokens`、`temperature`（默认按 [MODEL §5](../../docs/MODEL.md#5-采样建议官方) 设 `1.0`、`top_p=0.95`，显式传 `0` 走贪心快路径）、`top_p`、`top_k`、`seed`、`stop`、`stream_options.include_usage`。非支持字段（如多模态、`n>1`、`logprobs`）在入口以 HTTP 400 明确拒绝。
     - 推理与工具调用解析：流式与截断场景采用与 `tools/text_codec.py` 共享分隔常量的增量状态机（`</think>` 前输出 `reasoning_content`，之后输出 `content`，遇 `\n\n<｜DSML｜ calls>` 缓冲直至闭合并委托 `codec.parse_completion()` 生成带 `call_<n>` 编号的 OpenAI `tool_calls`，返回 `finish_reason:"tool_calls"`）；达到 `max_tokens` 截断时平滑返回 `finish_reason:"length"` 而不崩溃。
     - `GET /v1/models`：返回当前加载的单一模型元数据。
     - `GET /health`：返回状态（`loading`/`ready`/`busy`/`unhealthy`）、引擎版本/SHA/dirty、子进程存活、队列深度与会话位置；`loading`/`unhealthy` 返回 HTTP 503。
     - `GET /metrics`：默认返回 JSON，支持 `?format=prometheus` 或 `Accept: text/plain` 文本导出，涵盖引擎版本、加载耗时、峰值 RSS、请求计数/队列/取消、prompt/completion token 计数、TTFT/TPOT 及 runner 分项耗时。

4. **非破坏扩展接缝**：
   - **路由/Engram trace 导出接缝**：一次性 CLI 预留 `--trace FILE` 与 `DF_MODEL_TRACE` 命名空间；`df_model_run.stdio/1` 在 `ready.capabilities.trace_hooks` 声明支持列表（P0088 为 `[]`），在 `generate.extensions` 接收扩展配置（未协商键返回 `code:"unsupported_extension"`），在 `done.metrics.extensions` 与 `/metrics` 预留只增不改字段。W3 规范与后续 trace 实现接入无需修改既有协议版本或破坏客户端。
   - **离线 `pack` 加载器接缝**：运行器仅通过 `df::artifact::ModelArtifact` 抽象获取 `weights()` 与 `engram_sources()`；后续 `src/artifact/` 接入离线 `pack` 格式（或 CLI 增加 `--pack` 别名）对 `--serve-stdio`、采样层与 `serve/` 完全透明。

## 后果

- 将常驻服务、确定性采样、EOS 早停与 OpenAI API 收束在 `src/program/` 与 `serve/` 两层，全量验证可在小尺寸 `df_model_runner_exec` 与标准库 HTTP 测试上秒级完成，无需新增第三方依赖或触发昂贵 Python 真实权重参照。
- 本阶段不改动 `src/block/`，独立请求 `reset:true` 仍包含 `ModelSession` 构造耗时（实测约 23.2 s）；后续只需在 `ModelSession` 落地就地 `reset()` 即可把全部 ~41.5 s 加载成本分摊至毫秒级。
- 详细消息 schema、状态机边界、文件归属与 W1/W3 协调矩阵归 `scratch/p0088-boundary-design.md`；获批后由 [P0088](../p0088-runner-serving-loop.md) 交付并在收尾更新 [BUILD](../../docs/BUILD.md) §3.1/§3.3/§7.5。
