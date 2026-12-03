---
id: D0063
title: CPU 常驻线程池、亲和策略与并行运行契约
status: accepted
created: 2026-12-02
updated: 2026-12-03
replaces: []
superseded-by: []
---

## 背景与问题

引擎 0.1.86 已在 ENV-A（双路 Intel Xeon Platinum 8350C，2×29 物理核 / 116 线程，NUMA 0 为 CPU `0–57`、NUMA 1 为 `58–115`，SMT 兄弟为相邻奇偶号 `2k, 2k+1`，962 GiB RAM，支持 AVX-512F/BW/DQ/VL + AVX-512 VNNI）完成 CPU scalar 主干闭环。P0085 四步实测（`Hello world`，3 worker、CPU `0,2,4`、LUT 与投影行并行开启）模型耗时 807.810 s、外层墙钟 850.912 s（[P0085 测量](../../bench/results/2026-11-30-p0085-projection-parallel/README.md)）。

当前 CPU 并行存在三处结构瓶颈：

1. **逐次建销线程开销**：`src/quant/row_parallel.h` 在每次投影调用内现创建并 `pthread_join` worker。单 token 40 层已触发约 936 次线程波次（路由专家 720 + 注意力投影 200 + Indexer 16）；扩展至 29/58 核时，每 token 数万次内核线程创建/回收与栈抖动将抵消并行收益。
2. **剩余热点仍单线程**：P0085 归因显示 `attention_body`（170.760 s，15.45%）、`shared_expert`（132.522 s，11.99%）、`head`（49.174 s，4.45%）与 `engram` `wkv`（29.048 s，2.63%）合计 381.5 s 仍串行执行；其中 `src/quant/shared_expert.cpp` 与 `src/attn/engram.cpp` 直接循环调用 `fp8_grouped_dot[_core]` 而未接入 `project_rows`。多核扩展下这些串行区段将主导总耗时。
3. **缺少统一平台底座**：尚无 `src/platform/` 常驻池、亲和绑定与对齐分片原语，无法干净承接多核扩展与后续 `src/kernels/cpu/` AVX-512F / VNNI（`K-E6`）微核。

## 决策驱动

- 保留既有默认 CPU scalar 路径与 P0082/P0085 逐次建销行为（新优化全部默认关闭），不破坏 `quant.expert.parallel` 与 `block.encoder_group.contract` 的 `--wrap=pthread_create/join` 探针。
- 遵循 `AGENTS.md` 规则 4 与 D0060 结论 7：内部调度不进 `include/df/` 公共头；不引入 OpenMP、`libnuma` 等额外依赖，保持 [BUILD §2](../../docs/BUILD.md#2-工具准备) 依赖基线与 `check_compile_flags.py` 约束。
- 常驻 worker 跨批次复用时必须显式保持 [BUILD §7.2](../../docs/BUILD.md#72-八模式-mxcsr) 八模式 MXCSR（含 sticky 清空/置满）与确定性异常传播，同时为 `src/kernels/cpu/` SIMD 留出微核对齐与 NUMA 身份接缝。
- 下游 CPU 加速路径按 [MODEL §4](../../docs/MODEL.md#4-精确性链条) 直接对照已验证 C++ scalar（开关关闭 vs 开启），不以单线程 Python 真实权重重算阻塞迭代。

## 备选方案

- **继续扩大逐次 `pthread_create`/`pthread_join` 覆盖面**：29/58 核下线程建销开销随核数与算子数放大；否决。
- **引入 OpenMP 或第三方线程池（如 TBB）**：破坏零外部依赖与 `check_compile_flags.py` 编译基线，难以精确控制每批 MXCSR 传播、部分创建失败回退与 ASan/LSan 析构清理；否决。
- **原地替换 `DF_EXPERT_ROW_PARALLEL` 而不设常驻池独立开关**：破坏 P0082/P0085 逐次创建探针测试，且无法独立 AB/BA 测量常驻池本身收益；否决。
- **采纳**：在 `src/platform/` 建立私有静态库 `df_platform` 常驻线程池，配独立开关、物理核/NUMA 亲和策略、每批 MXCSR 传播、确定性异常屏障与 SIMD 对齐接缝。

## 结论

### 1. 模块位置与构建边界

- 常驻线程池与亲和实现落位 `src/platform/`，编译为私有 CMake 静态库 `df_platform`（命名空间 `df::platform`），私有链接 `df_cxx_baseline`、`df_strict_fp`、`df_sanitize` 与 `Threads::Threads`。
- 根 `CMakeLists.txt` 先于 `src/quant` 无条件加入 `add_subdirectory(src/platform)`，使 `DF_TEST_SCOPE` 的 `all` / `quant` / `core` 及 `cpu-asan` / `cpu-asan-core` 均包含 `df_platform`。
- **不新增 `include/df/` 公共头**。模块依赖严格无环：`df_platform ← df_quant ← df_core ← df_attn ← df_block ← df_artifact ← df_model_run`。`src/quant/row_parallel.h` 保留为薄适配层。

### 2. Worker 生命周期与同步

- **零预热创建**：静态初始化阶段，以及常驻池关闭或有效并发度 ≤ 1 时，不创建任何线程。
- **惰性创建与显式 joinable**：首次进入有效并行分发时以显式 `PTHREAD_CREATE_JOINABLE` 属性创建 `workers - 1` 条常驻 worker（免疫宿主 detached 默认属性）；调用线程固定作为 worker 0 执行分片。
- **部分创建失败回退**：任一 `pthread_create` 失败（如 `EAGAIN`/`ENOMEM`）不抛异常、不死锁；以已存活的 `k + 1` 并发度执行当前及后续分发，`k = 0` 时全量在调用线程同步运行。
- **热路径零分配与节能休眠**：槽位数组预分配（上限 `kMaxWorkers = 256`，每槽 `alignas(64)` 避免伪共享），通过代际计数栅栏分发；短时有界 `_mm_pause()` 自旋后转条件变量/futex 休眠，兼顾连发低延迟与长驻进程空闲近零 CPU 占用。
- **重入与外部并发保护**：线程局部 `in_parallel_region` 标志将嵌套并行自动降级为当前线程串行；外部多线程并发进入池时串行化或安全回退串行，不竞争单批次状态。
- **确定性清理与 fork 安全**：进程退出析构唤醒并 `pthread_join` 全部已建 worker，保证 ASan/LSan（`detect_leaks=1`）零泄漏；注册 `pthread_atfork` 子进程回调重置池状态，不在子进程 join 父进程线程。私有构造接口允许测试独立建销局部池实例。

### 3. MXCSR 传播、异常与计时契约

- **每批 MXCSR 传播**：调用线程发布批次前读取 `caller_mxcsr = _mm_getcsr()` 写入只读批次描述；每条 worker 在执行分片前以 RAII 守卫保存自身空闲 MXCSR、加载 `caller_mxcsr`，在分片结束或异常展开时恢复原值。纯整数 scalar 算子不修改 SSE 标志，调用前后调用线程与全部 worker 在 [BUILD §7.2](../../docs/BUILD.md#72-八模式-mxcsr) 八模式 × sticky 清空/置满（16 态）下保持完整 MXCSR 一致（x87 不在探针覆盖中，沿用 [BUILD §3.2](../../docs/BUILD.md#32-cpu-fp4-专家行并行)）。
- **异常屏障与确定性重抛**：各分片在 worker 侧捕获 `std::exception_ptr`；调用线程必须等待全部已分发 worker 完成本批次后，按分片索引升序（`0..W-1`）重抛首个非空异常，确保栈缓冲与 span 生命周期安全及跨 worker 数一致的错误语义。各算子须维持对外失败不提交或会话失效契约。
- **分项计时隔离**：`df::profile::Scope` 仅在调用线程包覆并行区外层，worker 不触碰 `thread_local active_capture`，保持 `metrics/1` 调用计数与独占墙钟口径一致。

### 4. NUMA 与 CPU 亲和策略

- 仅使用 Linux 原生 `sched_getaffinity`、`pthread_setaffinity_np` 与 `/sys/devices/system/cpu/`、`/sys/devices/system/node/` sysfs，不引入 `libnuma`。
- 全部策略只在当前进程 `sched_getaffinity` 允许掩码内选取 CPU，不越界覆盖外部容器或 cgroup cpuset：
  - `off`（默认）：不主动绑核，完全尊重外部 `taskset` / `numactl` 调度。
  - `physical`：按 `(numa_node, core_id)` 去重 SMT 兄弟，优先每物理核 1 线程排布（在 ENV-A 上优先 NUMA 0 偶号物理核 `0,2,...,56`，继而 NUMA 1 `58,60,...,114`），超出物理核数后再回填 SMT 兄弟。
  - `numa:<id>`：限定在指定 NUMA 节点的允许物理核内绑定（如 ENV-A `numa:0` 对应单路 29 物理核，避免跨路 UPI 访存抖动）。
  - `list:<cpulist>`：按显式逗号列表绑定，校验每项均位于允许掩码内；语法非法或越界安全回退 `off`。
- 每条 worker 启动后缓存自身 `(worker_id, os_cpu, numa_node)`，通过分片描述符传递给计算回调。

### 5. 运行时开关契约（默认全部关闭）

| 环境变量 | 取值与默认值 | 语义 |
| --- | --- | --- |
| `DF_CPU_THREADPOOL` | `"1"`；默认关闭 | 开启 `df::platform` 常驻线程池；非 `"1"` 或未设时不建常驻线程，既有 P0082/P0085 开关沿用逐次创建路径 |
| `DF_CPU_THREADS` | 十进制 `1..256`；默认未设 | 含调用线程的总并发数。开启常驻池且未设时回退有效 `DF_EXPERT_ROW_WORKERS`，均未设默认 `2`；非法值安全回退串行 `1` |
| `DF_CPU_AFFINITY` | `off`（默认）\| `physical` \| `numa:<id>` \| `list:<cpus>` | 常驻池 worker 亲和策略；非法值安全回退 `off` |
| `DF_EXPERT_ROW_PARALLEL` | `"1"`；默认关闭（P0082 已有） | FP4 路由专家行并行；`DF_CPU_THREADPOOL=1` 时走常驻池，否则走既有逐次创建 |
| `DF_PROJECTION_ROW_PARALLEL` | `"1"`；默认关闭（P0085 已有） | FP8 线性与 BF16 分组收缩行并行；`DF_CPU_THREADPOOL=1` 时走常驻池，否则走既有逐次创建 |
| `DF_HEAD_PARALLEL` | `"1"`；默认关闭（P0087 新增） | 词表输出 `head`（`src/block/model_io.cpp`）输出行并行 |
| `DF_ATTENTION_PARALLEL` | `"1"`；默认关闭（P0087 新增） | 稀疏注意力 64 头并行（`src/attn/sparse_attention.cpp`）及 Indexer 行评分并行（`full_indexer.cpp`、`reindex_indexer.cpp`） |
| `DF_SHARED_EXPERT_PARALLEL` | `"1"`；默认关闭（P0087 新增） | FP8 共享专家行并行（`src/quant/shared_expert.cpp`） |
| `DF_ENGRAM_PARALLEL` | `"1"`；默认关闭（P0087 新增） | Engram `wkv` FP8 投影行并行（`src/attn/engram.cpp`） |

- 四项新增算子域开关仅在自身为 `"1"` **且** `DF_CPU_THREADPOOL=1`、有效并发度 `> 1` 时并行执行；其余情况均在调用线程串行，不创建线程。
- 生产运行期间上述环境变量须保持稳定；测试通过私有 `CpuThreadPool` 实例验证多并发度与故障注入。

### 6. 后续 CPU SIMD（`src/kernels/cpu/` AVX-512F / VNNI `K-E6`）接缝

- **对齐分片与上下文**：`df::platform::parallel_for(count, alignment, fn)` 将分片边界对齐至 `alignment` 的倍数（默认 `1`；SIMD 微核可传 `16` 或 `32` 以对齐 AVX-512 向量宽与 FP8 32 行 scale 块，消除跨 worker scale 块共享与伪共享），并向回调提供 `ParallelRange{begin, end, worker_id, numa_node}`，支持未来 `K-E6` 按 `worker_id` 索引无锁本地 scratch 及按 `numa_node` 绑定本地专家权重分片。
- **ISA 编译隔离**：`df_platform` 仅使用 baseline x86_64 指令（SSE2 `_mm_getcsr` / `_mm_setcsr` / `_mm_pause`），不启用 `-march=`、`-mfma` 或 `-mavx512*`，完全符合现有 `check_compile_flags.py` 规则。未来 AVX-512F / VNNI 微核独立编译于 `src/kernels/cpu/`（`df_kernels_cpu`），由独立运行时开关与 CPUID 检测门控，外层直接复用 `df_platform` 线程调度与 MXCSR 保护。
- **验证链衔接**：依 [MODEL §4](../../docs/MODEL.md#4-精确性链条)（并与并发推进的验证链补充决策一致），保持逐位等价的 CPU 并行路径以已验证 C++ scalar（开关关 vs 开）为直接参照，不重跑单线程 Python 真实权重参照；未来改变归约/整数格的 `K-E6` 路径另按误差界与冻结提示词质量门禁验收。

## 后果

- `src/platform/` 成为全仓唯一的 CPU 并行调度底座，后续多核与 AVX-512F/VNNI 优化不再重复实现 pthread 管理。
- 所有新增开关默认关闭，合入后零改动默认 scalar 行为与既有 P0082/P0085 线程探针回归。
- 启用常驻池的进程在退出析构前持有 `workers - 1` 条常驻线程，须通过 ASan/LSan 零泄漏验证；若与长驻服务进程（如未来 `df_model_run` 常驻模式）组合，休眠策略须确保空闲零忙等。
- 本决策随 P0087 落地生效。
