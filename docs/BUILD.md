# BUILD.md — CPU 构建、运行与测试契约

本页归档 C++ 构建契约、操作命令、支持环境与测试运行入口；数值规格见 [QUANT](QUANT.md)、[FFN](FFN.md)、[ATTENTION](ATTENTION.md)、[BLOCK](BLOCK.md)。

**来源标记**：**[D]** D0005/D0007/D0013/D0016/D0017/D0018/D0019/D0062/D0065 决策 · **[代码]** 本仓构建文件（`CMakeLists.txt`、`CMakePresets.json`、`cmake/`、`tests/CMakeLists.txt`）· **[实测]** 下述支持环境中的实测结果。

## 1. 支持环境

首批支持声明只覆盖下表实测配置，全仓以 **ENV-A** 指代；其他编译器、工具版本、操作系统与 CUDA translation unit 均未验证，不从本表推定支持。[D][实测]

| 项 | 实测配置 |
| --- | --- |
| 平台 | Linux 5.15.0-72-generic x86_64，Ubuntu 26.04 LTS，glibc 2.43；Intel Xeon Platinum 8350C 双路（含 FMA） |
| 编译器 | `g++ (Ubuntu 15.2.0-16ubuntu1) 15.2.0` |
| CMake / CTest | 4.4.4（pip 包 `cmake`） |
| 生成器 | Ninja 1.13.2（pip 包 `ninja`） |
| Python | 3.12.8（miniforge，conda-forge，GCC 13.3.0 构建） |
| Git | 2.54.0 |

`cmake_minimum_required` 与 preset schema 声明 3.21，是所用命令与 preset 特性的下限，不是已验证的支持版本。[代码]

CMake 只接受 GCC 与 Linux x86_64，其余在 configure 时 FATAL_ERROR；该拒绝分支本机未演练。[代码]

## 2. 工具准备

CMake、CTest 与 Ninja 装入运行测试的同一 conda 环境，经 conda 或 pip 安装，同一工具不混用两种来源；构建本身不联网、不自动安装，工具缺失时 configure 失败。[D] 实测环境的安装命令：

```bash
python3 -m pip install cmake ninja tokenizers==0.22.1
```

换用其他 conda 环境即换用其中的工具版本，须重新验证后才扩展本页支持声明。[D]

P0081 文本编码工具、`tools.text_codec` 和 `tools.bench_prompts` 使用 `tokenizers==0.22.1`。CTest 使用 configure 时选定的 Python；依赖装在独立环境时传 `-DPython3_EXECUTABLE=/absolute/path/to/python`。测试自行创建小词表工件，缺依赖时报错，不跳过编码对照；引擎 C++ target 不链接 tokenizer。[代码]

## 3. 命令

在仓库根目录执行；二进制目录为 `build/<preset>`（已 git-ignore）。源码目录内直接构建会在 configure 时被拒绝，但 CMake 在拒绝前已写入 `CMakeCache.txt` 与 `CMakeFiles/`，须手动删除。[代码][实测]

```bash
cmake --preset cpu-debug
cmake --build --preset cpu-debug
ctest --preset cpu-debug -j <n>
```

Release 将三处 `cpu-debug` 换为 `cpu-release`。从其他目录运行测试用 `ctest --test-dir <repo>/build/<preset>`。[实测] `ctest --preset cpu-release-fast` 是排除长测试的便捷入口；每提交仍须运行变更组件及直接下游的定向测试，涉及 `golden` 时用不带 `-fast` 的 preset 按名称选择，或在驱动支持时用 `--case`。P 收尾与合入前跑全量；复测墙钟使用同机同 `-j` 并记录参照缓存状态。下游 CPU 加速的数值门禁按 [MODEL §4](MODEL.md#4-精确性链条) 以默认 C++ scalar 关/开直接比较，不重跑 Python 真实权重。不启用 CUDA 语言，不需要 GPU、Torch/TileLang 或模型权重。[代码][实测]

越界与未定义行为检查配置把三处换为 `cpu-asan`：Debug，`DF_SANITIZE=ON`、`DF_TEST_SCOPE=quant`，只构建 quant 生产库与测试执行器，只注册 quant C++ 测试与其编译选项检查。测试 preset 设 `ASAN_OPTIONS=detect_leaks=1:halt_on_error=1:exitcode=86` 与 `UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1`，任何 sanitizer 报告使对应测试失败。依赖 GCC 自带的 libasan/libubsan，实测于 §1 的 GCC 15.2.0；工具链缺这些库时构建失败，不 skip。[D][代码][实测]

仓库纪律独立检查：分支增量用 `python3 tools/check_repo.py --range <base>..<tip> --strict`；合入后的范围用 `<merge>^1..<merge>`，包含合并提交与版本递增。`--audit --strict` 检查治理起点以来全部提交。Oracle / Bench trailer 的路径按所属提交的 Git 树解析，Bench 必须是 `bench/results/` 下的目录；后续删除或改名不影响历史有效性，未提交文件不构成提交证据。[代码]

### 3.1 token-id 模型运行器

`df_model_run` 读取固定模型 checkpoint 与 §7.6 生成的 Engram 三表；加载对象持有只读映射和 `wo_a` 的 BF16 转换缓冲，生命周期覆盖模型会话。专家保持压缩格式，Engram 逐 token 读取两层选中行。`DF_ARTIFACT_LOAD_PARALLEL=1` 且 `DF_CPU_THREADPOOL=1` 时通过常驻线程池按 32 行块并行转换 40 层 `wo_a`（默认关闭保持串行，[P0093 测量](../bench/results/2026-12-04-p0093-artifact-load-parallel/README.md)）；`DF_SESSION_INIT_PARALLEL=1` 且 `DF_CPU_THREADPOOL=1` 时并行执行 `ModelSession` 只读权重校验（默认关闭，ENV-A 58 核 `session_init_seconds` 23.376→1.661 s / 14.07×，[P0095 测量](../bench/results/2026-12-08-p0095-session-reset-init/README.md)）；可选 `DF_ARTIFACT_PREFETCH`（`sequential` / `willneed`，默认关闭）对非 Engram 表与非路由 `w_packed` 施加最佳努力 `madvise`。[代码][实测]

```bash
cmake --build --preset cpu-release --target df_model_run
build/cpu-release/src/program/df_model_run \
  --checkpoint <snapshot> --engram-tables <engram_tables.bin> \
  --tokens 3 --capacity 3 --generate 2 --logits <new-logits.bin>
```

`--tokens` 为逗号分隔的十进制 token id；`--generate` 为提示序列后的额外回喂次数，容量覆盖两者总步数。stdout 每步输出一行 JSON：`position` 为执行后的 1-based 位置，另含 `token_id` 与 `greedy_token`（启用采样时附加 `sampled_token`）。可选 `--stop-token-id ID[,ID...]` 命中即停不回喂；可选 `--temperature`、`--top-p`、`--top-k`、`--seed` 启用确定性采样（`temperature=0` 或 `top_k=1` 走贪心快路径）。可选 `--logits` 向新文件依次写入每步完整词表的 little-endian uint32 位模式，无文件头；已有文件拒绝覆盖。运行失败写 stderr 并非零退出。[代码]

常驻 IPC 模式 `df_model_run --serve-stdio --checkpoint <snapshot> --engram-tables <engram_tables.bin> --capacity N` 与一次性参数互斥：加载 `ModelArtifact` 一次后输出 `df_model_run.stdio/1` 协议 `ready` 握手（含构建版本/SHA/dirty 与 `capabilities.trace_hooks` 扩展位），按 NDJSON 处理 `ping`、`reset`、`generate`（支持 `reset:true/false`、采样、`stop_token_ids`、`profile` 与 `extensions`）、相邻步非阻塞 `cancel` 与 `shutdown`/EOF；同容量 `reset` 经 `ModelSession::reset()` 与 `EngramLookup::reset()` 就地重置（ENV-A 实测 < 0.2 ms），变容量先建后换保持失败原子性。`DF_CED_PREFILL=1`（默认关闭，可选 `DF_CED_REPLAY_WINDOW` 默认 128、`DF_CED_CHUNK_SIZE` 默认 64）在长于重放窗的提示词前缀仅运行编码器 0–19 与层 20 KV-only 投影，仅末尾 `W` token 重放解码器 20–39，短提示词（`L <= W`）与启用 `routing` trace 时保持 40 层逐位一致（[D0069](../plan/decisions/d0069-ced-prefill-bounded-replay.md)，[P0096 测量](../bench/results/2026-12-10-p0096-ced-prefill/README.md)）。契约见 [D0065](../plan/decisions/d0065-sampling-scaled-overflow.md)（继承 D0064）与 [D0068](../plan/decisions/d0068-session-reset-init-contract.md)。[D][代码][实测]（P0088、P0095、P0096）

### 3.2 CPU FP4 专家行并行

`DF_EXPERT_ROW_PARALLEL=1` 启用 `expert` 的输出行并行；其他值或未设置时串行。`DF_EXPERT_ROW_WORKERS` 为包含调用线程的 worker 数，接受十进制整数 `1..256`；启用但未设置时为 2，非法值回退串行，实际数量不超过输出行数。每次投影读取配置，进程执行期间环境变量须保持稳定。[代码]（P0082）

```bash
DF_EXPERT_ROW_PARALLEL=1 DF_EXPERT_ROW_WORKERS=3 \
  ctest --preset cpu-release -R 'quant.expert|core.moe|core.full_moe|core.ffn' --output-on-failure
```

普通与 construction-bound FP4 专家投影使用相同行分发；每次投影以显式 joinable 属性创建 worker 并在返回前 join，资源创建失败时调用线程补齐未启动分片。关闭开关不创建线程。构建通过 CMake `Threads::Threads` 链接系统线程库。[代码]

`quant.expert.parallel` 以已验证串行输出为参照，覆盖 worker 数、非整除分片、非法配置、创建失败、宿主 detached 默认属性及普通/bound 路径。环境验收覆盖调用线程与 worker 的八模式 MXCSR × 状态位清空/置满；worker 创建、进入、退出分别采样 MXCSR，x87 不在该探针覆盖中。该 suite 自持执行器参数与环境，不接受 `--case` / `--exe-arg`。[代码][实测]

开关两侧测量与复现命令：[2026-11-26 P0082](../bench/results/2026-11-26-p0082-cpu-row-parallel/README.md)（ENV-A、0.1.79+dirty）。同进程交错测量包含普通/bound 两入口、四种形状与 2/4/8 worker；结论仅适用于记录的后台负载。[实测]

### 3.3 文本连续生成与 CPU 测量

`tools/text_generate.py` 复用 §7.5 文本 codec，将原始文本或聊天消息接到 `df_model_run`。文本入口的 `--generate N` 表示 **N 个输出 token**（至少 1）；它将底层回喂次数设为 `N-1`，容量至少为 `prompt token 数 + N - 1`。最后一个 prompt 位置的预测是首个输出，之前的预测仅保留在 `steps`。默认固定步数运行，不因 EOS 提前停止。[代码]（P0083）

```bash
python3 tools/text_generate.py \
  --runner build/cpu-release/src/program/df_model_run \
  --checkpoint <snapshot> --engram-tables <engram_tables.bin> \
  --tokenizer third_party/reference/tokenizer.json \
  --text 'Hello world' --capacity 4 --generate 3 \
  --metrics <new-metrics.json> --logits <new-logits.bin>
```

`--text`、`--text-file`、`--messages` 三选一；文件参数接受 `-` 读取 stdin，聊天选项沿用 codec。默认固定步数贪心运行；可选 `--stop-on-eos` 按 tokenizer 的 EOS 提前停步，可选 `--temperature`、`--top-p`、`--top-k`、`--seed` 透传至 `df_model_run`。stdout 单个 JSON 包含原始输入、`prompt_token_ids`、`generated_token_ids`、`generated_text`、所有步骤及底层命令；解码跳过特殊 token，原始 ID 始终保留。子进程失败或步骤协议不完整时非零退出。[代码]

`df_model_run --metrics FILE` 独占创建 JSON 文件，以 steady clock 分开记录 artifact/lookup/session 初始化、prompt 消费、后续回喂及逐步 Engram 供行/模型计算/输出时间；`peak_rss_kib` 为 Linux 进程峰值 RSS。首个输出的计算包含在 prompt 时间中，generation 时间仅含后续回喂；加载期只读映射的缺页成本可能落在计算期。[代码]

`bench/p0083_text_baseline.py` 在相同 CPU 亲和下依次执行串行和指定 worker 的行并行，记录 checkpoint 索引、tokenizer、Engram 表、执行器与源码指纹，以及 version/git_sha/dirty、硬件、前后后台进程与负载；完整 logits 和文本输出两侧须相同。`--output` 必须为新目录。每侧新进程、不驱逐文件页缓存，须独占重负载时段，不能把先后运行解释为同等冷缓存；计时不运行 oracle。`--build-dir` 指定本树 Release 构建，计时前刷新版本并构建运行器；`wall_seconds` 包含 Python 编解码与进程启停，metrics 的 `total_seconds` 为加载及各步骤计时区段之和。[代码]

P0083 ENV-A 实测（`0.1.82+dirty`）：固定两 prompt + 两回喂，串行/3-worker 外层墙钟 1889.56/1281.23 s，峰值 RSS 约 40.41 GiB，两侧完整 logits 相同。顺序单次、未驱逐缓存；分项、环境、复现与适用范围见 [基线记录](../bench/results/2026-11-27-p0083-text-generation-baseline/README.md)。本轮未改动组全回归 Debug/Release 分别 6245.78/4210.74 s，artifact 黄金测试分别 749.05/333.15 s，模型组与 artifact 组 ASan 分别 1791.79/1279.31 s；构建与测量分开计时。[实测]

### 3.4 CPU FP4 专家乘积查表

`DF_EXPERT_PRODUCT_LOOKUP=1` 启用 FP4 专家分组点积的乘积查表；未设置或其他值保留生产 scalar 路径。普通、construction-bound、线性层与 trace 共用该分发，可与 §3.2 行并行组合；进程执行期间环境变量须保持稳定。[代码]（P0084）

```bash
DF_EXPERT_PRODUCT_LOOKUP=1 DF_EXPERT_ROW_PARALLEL=1 DF_EXPERT_ROW_WORKERS=3 \
  ctest --preset cpu-release -R 'quant\.(compute|linear|expert)|core\.(moe|full_moe|ffn)' --output-on-failure
```

查表首次调用初始化进程共享只读表，初始化和后续计算均使用整数位运算。逐项加法、两个 scale 的乘法顺序和跨块累加仍由生产 scalar 算术完成。[代码]

开关两侧微基准与复现入口：[2026-11-27 P0084](../bench/results/2026-11-27-p0084-product-lookup/README.md)（ENV-A、0.1.82+dirty），包含普通/bound、固定 1/2/4 worker 的稳态与进程首次调用测量。[实测]

`bench/p0083_text_baseline.py --comparison product-lookup --workers 3` 复用 §3.3 文本入口，固定行并行，只切换查表；默认 `--comparison row` 则固定查表关闭。共享 `/tmp/dsv41fzp-benchmark.lock` 的 `flock` 用于独占测量窗口。[代码] P0084 ENV-A、0.1.83 实测四步短文本：scalar/lookup 墙钟 1269.555/1147.313 s，完整 logits 相同；顺序单次、未驱逐页缓存，分项、环境与复现见 [端到端记录](../bench/results/2026-11-27-p0084-text-lookup/README.md)。[实测]

### 3.5 CPU 层级归因与热点对照

`DF_MODEL_PROFILE=1` 与 `df_model_run --metrics FILE` 同时启用逐步分项计时；其他值或未给 metrics 时不采集分项。`metrics/1` 的每步新增 `components` 数组，各项为 `layer`、`component`、`calls`、`seconds`；层号 `0..39` 对应主干层，`-1` 为模型首尾。类别覆盖 `routed_experts`、`shared_expert`、`attention_projection`、`attention_body`、`mhc`、`head` 与 `engram`。嵌套区段记录扣除子区段后的独占墙钟时间，只输出实际调用项；未归类的模型时间仍包含在 `model_seconds`。采集只累加整数 steady-clock tick，在模型调用后转换为秒；关闭分项时不读取分项时钟。同设 `DF_MODEL_PROFILE_DETAIL=1`（默认关闭）时另展开 `routed_{router,act_quant,fp4_gemv,swiglu}` 与 `attention_{compressor,indexer,sparse}` 子区段，保持互斥无重复计时且不改动 `metrics/1` schema（[D0067](../plan/decisions/d0067-cpu-b1-remaining-hotspots.md)）。[代码]（P0085/P0094）

`bench/p0083_text_baseline.py --comparison profile` 执行一次四步归因；`--comparison hotspot --optimization-env <DF_新优化开关>` 执行 off/on/on/off 两对，要求完整 logits、steps、token、文本一致，并比较各侧两次 model/外层墙钟的中位耗时。两种模式均固定 LUT 开启、行并行 3 worker、`Hello world`、capacity=4、generate=3；hotspot 强制关闭分项计时。各次新进程、无预热、不驱逐共享页缓存；硬件、亲和、来源指纹、每次结果及中位数进入 manifest。P0085 两种模式由脚本内部持有 `/tmp/dsv41fzp-benchmark.lock`，调用时不再套外层 `flock`；既有 row/product-lookup 模式沿用 §3.4 的外层锁。[代码]

`DF_PROJECTION_ROW_PARALLEL=1` 对 FP8 线性层和 BF16 分组收缩启用输出行并行；未设置或其他值保持串行。它与 FP4 专家开关独立，共用 §3.2 的 `DF_EXPERT_ROW_WORKERS` 解析、连续行分片、joinable worker 与创建失败回退。输入激活量化只运行一次，单行乘法、加法、scale 与 BF16 舍入顺序不变；BF16 分组收缩在全部行成功后统一提交输出。共用这些原语的注意力、Indexer、Compressor 与 Engram 均受开关控制。运行期间环境变量须保持稳定。[代码]（P0085）

ENV-A、`0.1.84+dirty` 四步实测中，注意力投影占模型时间 40.30%；固定 LUT、3 worker、CPU `0,2,4` 的投影开关 AB/BA 四跑，完整 logits/steps/token/文本一致，外层墙钟中位数由 1157.813 s 降至 850.912 s（26.51%），模型计算由 1113.980 s 降至 807.810 s（27.48%）。新进程、无预热、未驱逐共享页缓存；完整方法与数字见 [P0085 记录](../bench/results/2026-11-30-p0085-projection-parallel/README.md)。[实测]

### 3.6 路由 / Engram trace 导出与放置仿真

可选 `df_model_run --trace FILE [--trace-fields routing,engram]`：在请求开始前独占创建新文件，已有文件拒绝覆盖；字段默认两者，允许非空子集。省略 `--trace` 时不采集（热路径最多一次空指针判断；不分配、不加锁、不计时、不影响 MXCSR 或数值）。stdout 步协议与 `df_model_run.metrics/1` 不变。

文件为 NDJSON：首行 `schema: "df_model_run.trace/1"`，含 `version`、`git_sha`、`dirty`、`layers: 40`、`topk: 6`、`engram_layers: [1,14]`、`engram_columns: 24`。后续每个成功提交步写一行，含 1-based `position`、`phase`（`prompt` 或 `generation`）、`token_id`，及选中的字段：`routing` 按层 `0..39` 包含 `{layer, experts, weights_hex}`，每层六个专家 ID 及与其同序的八位十六进制 FP32 权重位模式；`engram` 含键 `"1"` 与 `"14"`，各 24 个有符号整型行号、按 lookup 输出顺序。不输出失败步。

持久化 `df_model_run.stdio/1` 已接入 `ready.capabilities.trace_hooks: ["routing", "engram"]` 与 `extensions: ["trace", "logits"]`；`generate.extensions.trace` 接受 `{ "path": "<new-file>", "fields": ["routing", "engram"] }`，`extensions.logits` 接受 `{ "path": "<new-file>" }` 独占输出 little-endian uint32 logits，未知扩展返回 `unsupported_extension`，摘要位于 `done.metrics.extensions`（[P0091](p0091-trace-profile-placement.md)）。`tools/trace_analyze.py` 与 `src/core/placement/` 提供离线路由热度与分层放置/Engram 行缓存仿真。[代码]

### 3.7 CPU 常驻线程池与多核扩展

`DF_CPU_THREADPOOL=1` 启用 `src/platform/`（`df_platform`）进程级惰性常驻线程池；未设置或其他值保持既有串行及 P0082/P0085 逐次建销路径。`DF_CPU_THREADS` 指定含调用线程的总并发度（`1..256`，未设回退 `DF_EXPERT_ROW_WORKERS`，均未设默认 `2`，非法值回退 `1`）；`DF_CPU_AFFINITY` 可选 `off`（默认）、`physical`（物理核优先）、`numa:<id>` 或 `list:<cpus>`，仅在继承 `sched_getaffinity` 掩码内绑核。新增算子域开关 `DF_HEAD_PARALLEL`、`DF_ATTENTION_PARALLEL`、`DF_SHARED_EXPERT_PARALLEL`、`DF_ENGRAM_PARALLEL`（均默认关闭）仅在自身与 `DF_CPU_THREADPOOL` 同为 `"1"` 时生效；完整契约见 [D0063](../plan/decisions/d0063-cpu-threadpool-contract.md)。[D][代码]（P0087）

ENV-A、`0.1.88+dirty` 整合版四步 `Hello world`（LUT 开、新进程、不驱逐页缓存）相对 P0085 3-worker 基线，双锁独占 AB/BA：同 3 核（`list:0,2,4`）墙钟中位数 850.801→610.907 s、模型 807.731→567.485 s（1.42×）；单路 29 核（`numa:0`）墙钟 848.764→245.037 s、模型 805.718→201.980 s（3.99×）。两组完整 logits、token、文本与 steps 一致，前后依赖指纹不变；安全 manifest 见 [3 核](../bench/results/2026-12-03-p0087-cpu-threadpool/integration-abba3-manifest.json) / [29 核](../bench/results/2026-12-03-p0087-cpu-threadpool/integration-abba29-manifest.json)。[实测]

最终屏障版历史双路 58 物理核（`physical`，`0.1.86+dirty`）模型中位数 807.868→169.293 s（4.77×）、墙钟 850.723→212.288 s，归因 `routed_experts` 占 63.18%。该结果保留历史版本口径；整合树的生产源码、文本执行链及规范化 Release 编译命令与其一致，MODEL 仅验证规则变化，复用核验见 [58 核执行链](../bench/results/2026-12-03-p0087-cpu-threadpool/integration-reuse58-manifest.json)。微基准与复现命令见 [P0087 记录](../bench/results/2026-12-03-p0087-cpu-threadpool/README.md)。[实测]

`DF_CPU_SIMD=1`（或 `avx512`，默认关闭）启用 `df_kernels_cpu` AVX-512F 位精确微核（CPUID 检测回退、RAII MXCSR `0x1F80u` 保护，契约见 [D0066](../plan/decisions/d0066-cpu-simd-kernel-contract.md) 与 [D0067](../plan/decisions/d0067-cpu-b1-remaining-hotspots.md)），覆盖 FP4/FP8、BF16 矩阵乘、`mhc`、`attention_body` 与 RoPE 因子缓存，并与 `DF_CPU_THREADPOOL=1` 16 行对齐分发组合；`DF_ROUTER_PARALLEL=1` 与 `DF_MHC_PARALLEL=1`（默认关闭）分别管控 `router` 与 `mhc` 并行（ENV-A 实测 `mhc` 并行开销高于收益，推荐保持 `DF_MHC_PARALLEL=0`）。ENV-A 58 核四步模型中位数：P0090 185.847→155.362 s（-16.40%，[P0090 记录](../bench/results/2026-12-04-p0090-cpu-avx512-b1/README.md)）；P0094（含 `DF_ROUTER_PARALLEL=1`）164.796→50.194 s（-69.54% / 3.28×），logits 逐位一致，见 [P0094 记录](../bench/results/2026-12-09-p0094-cpu-b1-hotspots/README.md)。[D][代码][实测]

## 4. target 契约

选项按 target 施加，不经全局 `CMAKE_CXX_FLAGS`、`include_directories` 或全仓 `-march` 传递；`CMAKE_CXX_EXTENSIONS` 关闭。[D][代码]

| 名称 | 类型 | 作用 |
| --- | --- | --- |
| `df_cxx_baseline` | INTERFACE | C++20（`-std=c++20`，无 GNU 扩展），`-Wall -Wextra -Wpedantic`；不开 `-Werror`，不禁用 exceptions/RTTI |
| `df_strict_fp` | INTERFACE | `-fno-fast-math -ffp-contract=off`；Debug 与 Release 均生效，数值 target 显式链接 |
| `df_use_version_info(<target>)` | 函数 | 使 target 依赖版本刷新步骤并可包含 `df/version_info.h`；该头只应被单个 TU 包含 |
| `df_sanitize` | INTERFACE | `DF_SANITIZE=ON` 时带 `-fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer`（编译与链接），否则为空；挂到 platform/quant/core 生产库、对应执行器与公共消费者 |
| `df_platform` | STATIC | 私有常驻 CPU 线程池与 Linux sysfs 亲和底座（`src/platform`，不进 `include/df/`）；私有链接 `df_cxx_baseline`、`df_strict_fp`、`df_sanitize` 与 `Threads::Threads`；全部 scope 构建 |
| `df_kernels_cpu` | STATIC | 私有 CPU SIMD 微核（`src/kernels/cpu`），仅此 target 施加 `-mavx512f -mavx512bw -mavx512dq -mavx512vl`（禁 `-march=`/`-mfma`），私有链接 `df_cxx_baseline`、`df_strict_fp`、`df_sanitize`；全部 scope 构建并由 `df_quant`/`df_core`/`df_attn` 私有链接 |
| `df_quant` | STATIC | 生产 quant 库（`src/quant`），公共头根为 `include/`，向消费者传播 C++20；私有链接 `df_platform`、`df_kernels_cpu`、`df_cxx_baseline`、`df_strict_fp`、`df_sanitize` 与 `Threads::Threads` |
| `df_core` | STATIC | 主干 router、routed 分支、完整 MoE、mHC/RMSNorm、FFN 子层及注意力前后投影 scalar（`src/core`），公共头根为 `include/`，向消费者传播 C++20；私有链接 `df_quant`、`df_kernels_cpu` 与上述 baseline/strict/sanitize；quant-only scope 不构建 |
| `df_attn` | STATIC | 单 query 无状态稀疏注意力、纯 SWA 单步组合、ratio-2 Compressor、主 KV/索引 K 双路压缩行、单 query Full Indexer、显式双路历史上的压缩注意力主体及单序列跨步编排 scalar（`src/attn`），公共头根为 `include/`，向消费者传播 C++20；私有链接 `df_core`、`df_quant`、`df_kernels_cpu` 与上述 baseline/strict/sanitize；正常与 core scope 构建，quant-only 不构建 |
| `df_block` | STATIC | layer.0 纯 SWA Block、layer.1 完整层、固定双层连续前向、固定二十层解码器 session、固定二十层编码器 session、token→logits 模型 session，以及 ratio-1/ratio-2 Full/Reuse Block scalar（`src/block`），公共头根为 `include/`，向消费者传播 C++20；链接 `df_attn`、`df_core`、`df_quant`，私有链接 baseline/strict/sanitize；正常与 core scope 构建，quant-only 不构建，不引入反向依赖 |
| `df_prefill` | STATIC | CED 编码器预填充与解码器 SWA 有界重放驱动（`src/prefill`、`include/df/prefill/ced_prefill.h`），公开链接 `df_block`、`df_attn`，私有链接 baseline/strict/sanitize；正常与 core scope 构建，quant-only 不构建 |

缓存变量 `DF_TEST_SCOPE` 取 `all`（默认）、`quant` 或 `core`，其他值在 configure 时 FATAL_ERROR。core scope 注册生产 router、routed 分支、完整 MoE、mHC/RMSNorm、FFN 子层、稀疏注意力及其合成 checkpoint 测试与编译选项检查，不注册旧 oracle、quant 测试或需独立专家执行器的 router 组合测试；依赖的 `df_quant` 仍按相同选项构建。[代码]

## 5. 数值前提

- 链接 `df_strict_fp` 的 target 在启用 `-mfma` 时仍不发生 FMA 收缩。实测 GCC 15.2.0 在 ISO C++ 模式、`-O2 -mfma` 下默认会收缩，因此必须显式 `-ffp-contract=off`；`-O0` 不收缩，收缩探针固定 `-O2 -mfma` 编译。[D][实测]
- 运行时前提：binary32、`FLT_EVAL_METHOD == 0`、RNE、正负零可区分、次正规数输出与输入不被冲刷（FTZ/DAZ 关闭）。检查程序在进程内切到向上舍入、FTZ、DAZ 后须识别违规，否则测试失败。[代码][实测]
- 检查的输入与期望值必须是编译期常量：运行时计算的期望值同样受被测环境影响，会掩盖违规。[实测]
- `CMAKE_CXX_FLAGS` 或任一配置专属 flags（含经 `CXXFLAGS` 环境变量传入的值）出现 `-ffast-math`、`-Ofast`、`-funsafe-math-optimizations`、`-ffp-contract=fast`、`-ffinite-math-only` 时，configure FATAL_ERROR。[代码][实测]
- 上述只是构建前提，不替代 quant 的格式、乘法与舍入 parity。

## 6. 版本元数据

- 每次 build 执行 `df_version_info` 步骤：读取 `VERSION`、`git rev-parse --verify HEAD`、`git status --porcelain --untracked-files=normal`，生成 `build/<preset>/generated/df/version_info.h`；内容未变时不改写，不触发重编。[D][代码][实测]
- dirty = 存在已跟踪改动（含暂存）或非忽略的未跟踪文件；`.gitignore` 覆盖的 `build/`、`scratch/` 不算。显示版本仅在 dirty 时为 `<VERSION>+dirty`，后缀不写回 `VERSION`。[D][代码]
- 改动工作树后只需 build，不需重跑 configure。[实测]
- 不在 Git 检出中构建、或源码目录不是 Git 顶层时，build 失败，不伪造 SHA 或 clean 状态。[代码][实测]
- 版本信息只反映最近一次 build 时的工作树；build 之后再改动不会反映到二进制，bench 工具须在运行时自行判定 dirty 并比对。[D]

## 7. 测试清单

全部测试经 CTest 统一注册，任一失败使 `ctest` 非零退出。`golden` 标签标记慢测及其全部无损分片，`*-fast` preset 排除该标签；其余测试按名称正则选择。名称前缀（`quant` / `core` / `attn` / `block`）跟随 `tests/` 子树，不等于 docs 领域，领域与正则的对应见 §7.5。[代码]

### 7.1 配置与运行

```bash
cmake --preset <preset>
cmake --build --preset <preset> [--target <target> ...]
ctest --preset <preset> [-j <n>]
ctest --preset cpu-release-fast [-j <n>]
ctest --test-dir build/<preset> -R '<正则>' [-E '<正则>'] --output-on-failure --no-tests=error
```

| preset | 构建 | `DF_TEST_SCOPE` | 注册的测试 |
| --- | --- | --- | --- |
| `cpu-debug` / `cpu-release` | Debug / Release | `all` | 全部：构建基线、Python 参照、生产 C++、合成 checkpoint、`tools.*` |
| `cpu-debug-fast` / `cpu-release-fast` | 同上 | `all` | 同上，排除 `golden` 标签 |
| `cpu-asan` | Debug + ASan/UBSan | `quant` | quant/platform 子树的生产测试与 `quant.compile_flags` |
| `cpu-asan-core` | Debug + ASan/UBSan | `core` | core/attn/block/artifact/platform 子树的测试与 `core.compile_flags` |

- `golden` 清单与 CTest `COST` 在 `tests/` 注册处登记；`-j` 优先调度高 `COST` 测试，数值是调度估计，不是测量结果。原 `golden` 按 suite、测试方法、checkpoint 场景或 MXCSR 模式分片，所有子项继承 `golden`，原有断言、模式和步数均保留。fast 不替代定向门禁；例如 `ctest --preset cpu-release -R '^attn\.swa_attention\.scalar\.(parity|environment)\.'`。P 收尾与合入前跑不带 `-fast` 的全量。[D][代码]
- 三种配置即 Debug、Release 与 ASan+UBSan，后者按 scope 拆成两个 preset。顶层 Python 参照只注册在 `all` scope；`block` 子树的 Python 参照与合成 checkpoint 测试也注册在 `cpu-asan-core`。[代码]
- Python 测试经 configure 时确定的解释器绝对路径运行并设 `PYTHONDONTWRITEBYTECODE=1`，不在源码树留缓存；脚本也可从任意目录以绝对路径直接运行。全部 CTest 不需要 GPU、Torch/TileLang、网络或真实权重。[代码][实测]
- 驱动约定：`--suite <名>` 选子集，`--case <片段>` 可重复；error、skip、无匹配均非零退出。`test_ratio1_reuse_attention.py` 保留无参数的原生 unittest 入口，CTest 用 `--suite`；encoder/decoder group 和 ratio-2 block 的参照驱动用原生 unittest 的 `Class.test_method` 或类名定向。[代码]

P0089 同机 `-j 24`、冷 Python 参照缓存实测（ENV-A，`0.1.86` baseline / `0.1.86+dirty` post）：Debug 全量 `2315.15→1597.74 s`、Release 全量 `2137.11→1365.10 s`；fast 分别 `486.88→488.75 s`、`106.05→104.97 s`。Debug-fast 为约 8.15 分钟，未达到设计约 2 分钟目标；P0089 硬验收为分钟级。原测量快照、当前源码差异与定向补验分开登记于 [正式证据 manifest](../bench/results/2026-12-03-p0089-gate-sharding/manifest.json)，[复现入口](../bench/results/2026-12-03-p0089-gate-sharding/reproduce.py) 默认核验日志/清单，`--commands` 输出原命令，`--recipe` 提供 baseline/当前 post 与 ASan 复跑步骤，`--local-sources` 另核验本地原证据哈希。[实测]

P0087 整合验证（ENV-A、`0.1.88+dirty`）：Debug 按平台 4 项（1752.22 s）+ 其余 299 项（`-j24`，1533.03 s）覆盖全部 303 个唯一测试，Release 单次 303/303（`-j24`，1360.00 s）；quant ASan 52/52（`-j8`，183.05 s），core ASan 156/156。core 两次后台时限分别保留 107、47 个通过项，再补 parity 与 runner 原 workers `1,3,4,7` 两片（1433.33 / 1282.63 s）；库存差集为空、无测试失败。P0089 C++ 局部 sanitizer wrapper 保留 ASan/UBSan 与泄漏检查。完整名单、日志哈希与执行链见 [整合验证 manifest](../bench/results/2026-12-03-p0087-cpu-threadpool/integration-validation-manifest.json)。[实测]

### 7.2 八模式 MXCSR

**八模式 MXCSR**（各领域页以此名引用）：默认、向上、向下、向零舍入、FTZ、DAZ、FTZ+DAZ 与解除溢出掩码。执行器或探针回报设置，并在每次被测调用前后核对完整 MXCSR，包含拒绝与异常路径，stdio 在核对窗口外；声明「状态位预置」的套件另在每种模式下分别预置状态位清空与置满。[D][代码][实测]

- 生产 C++ 的 parity / environment 定向集合使用八模式；`quant.codec.parity` 只用默认、向上舍入、FTZ、DAZ 四种。全域穷举（如 SwiGLU 的全部 BF16 gate 编码）只在默认模式执行一次，MXCSR 定向集合不重复全域。[代码]
- Python 参照的环境探针用标准库 `ctypes` 调 glibc `fegetenv` / `fesetenv`，按 Linux x86_64 的 `fenv_t` 布局设置并核对 MXCSR，不编译辅助库；要求 ENV-A 与硬件异常屏蔽，非支持环境失败（`quant.expert` 在非 glibc x86_64 上 skip，不构成验收）。含 Decimal 认证的参照允许新增 sticky 位；共享专家参照的环境用例为四种舍入 × 四种 FTZ/DAZ 组合与两种 sticky 初值，不用解除溢出掩码模式。[代码]

### 7.3 Sanitizer、执行器与编译选项

- `cpu-asan*` 的 `df_sanitize` 选项见 §4；测试 preset 设 `ASAN_OPTIONS=detect_leaks=1:halt_on_error=1:exitcode=86` 与 `UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1`，任何 sanitizer 报告使测试失败。[代码]
- ENV-A 的系统预载库（`/etc/ld.so.preload`）排在 libasan 之前。运行 sanitizer C++ 二进制时设 `LD_PRELOAD=$(g++ -print-file-name=libasan.so)`；CTest 只运行直接 C++ 测试时可同样设置。Python 驱动的测试将预载与 sanitizer 选项限定在 C++ 子进程，可用临时执行器包装脚本传给 `--exe`，避免给 Python 父进程预载。未预载导致的 loader 顺序失败不计 sanitizer 发现。[实测]
- 保留系统预载的另一种运行方式：设置 `ASAN_OPTIONS=verify_asan_link_order=0:detect_leaks=1:halt_on_error=1:exitcode=86` 与 `UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1`，使用 `ctest --test-dir build/<sanitizer preset>`，避免 preset 覆盖环境。P0082 的 expert 与直接下游验证采用此方式，仅关闭加载顺序检查。[实测]
- Python 驱动不整体预载：`--asan-exe <exe> --asan-preload <libasan.so>` 只对标记的 C++ 子进程设置预载与上述选项，父 Python、CTest 与编译器不预载。`--asan-exe` 在部分驱动中标记已列入 `--exe` 的路径、在另一些中追加执行器，以 `--help` 为准。[代码]
- 执行器位于 `build/<preset>/tests/<子树>/`：`df_<组件>_exec`（生产）、`df_<组件>_ckpt_exec`（§7.7 的真实权重对照，共享执行器）、`df_<组件>_consumer`（只用公共头）、`df_<组件>_contract --suite <suite>`（合同与环境）。quant 早期入口共用 `df_quant_exec`，router 与 routed 分支共用 `df_core_exec`。执行器以测试专用文本协议承载 shape 与原始编码，不是生产加载器、序列化或 pack 格式；非共享缓冲按精确长度分配，使越界对 ASan 可见。[代码]
- 支持重复 `--exe` 的驱动对同一输入只求一次上一级参照，供 Debug、Release、ASan 各执行器与普通 / trace 入口共享；跨配置验证宜一次驱动汇集三份执行器。[代码]
- 编译选项检查 `bb.compile_flags` 与 `core.compile_flags`（`all` scope）、`quant.compile_flags`（`cpu-asan`）、`core.compile_flags`（`cpu-asan-core`）覆盖 `compile_commands.json` 的每条命令：按 compilation entry 的目录解析源码路径，`src/` 要求 strict FP，`tests/` 不得泄漏 strict FP；仅 `bb_fp_env` 与两个收缩探针例外。全部命令要求有效的 `-std=c++20`，禁 fast-math、`-march` 与 `-fno-exceptions`，`-mfma` 仅用于收缩探针。正常配置无 sanitizer，两个 sanitizer profile 要求完整 ASan/UBSan 选项。新目标自动接受检查，未知源码类别、无法解析的命令与空数据库失败，不维护逐目标表。[代码]

### 7.4 测试层级

| 名称形态 | 内容 | 入口 |
| --- | --- | --- |
| `<组件>` | Python 参照对照独立期望（`Fraction` / Decimal 精确运算、格点搜索），不需要 C++ 构建 | `tests/<子树>/test_<组件>.py` |
| `<组件>.scalar.<suite>`，早期为 `<组件>.<suite>` | 生产 C++ 对照上一级 `ref/`、公共头消费者、合同 / 环境 / 认证、执行器协议负控 | `test_<组件>_scalar.py` 或 `test_<组件>_parity.py --exe <exec> --suite <suite>`；`df_<组件>_{consumer,contract}` |
| `<组件>.ckpt` | 由 spec 布局生成的合成 checkpoint 上，以缩小形状驱动真实执行器并与参照逐位对照，不读真实权重 | `tests/tools/test_ckpt_spec.py --spec <spec> --exe <ckpt exec>` |
| 源码变体敏感性 | 在临时源码副本编译注错变体，正确基线与变体都完成求值、且定向字段产生差异才计检出；编译失败、崩溃或拒绝不算检出，不改工作树 | `tests/<子树>/<组件>_sensitivity.py`；参数因脚本而异（常见 `--exe <Release exec> --build <Release build> --report <new json>`），以 `--help` 为准 |

敏感性脚本除 `quant.shared_expert.sensitivity` 外不进 CTest；`src/core` 与 `src/attn` 组件不再有敏感性、contract 与 consumer 测试。Block 的对外入口验证调用方输入；无状态前向保留失败不提交，解码组 session 验证运行失败后失效，环境/认证套件按各入口登记；内收的 ratio-1 Full / Reuse Block 只保留私有 parity、合同参考与真实权重入口。[代码]

### 7.5 按领域

各领域的正则互不重叠，合起来覆盖三种 scope 的全部注册测试。[代码]

- **构建基线与仓库**：`-R '^(bb\.|tools\.(check_repo|check_compile_flags|ckpt_inventory|bench_prompts|ref_cache)$|(quant|core)\.compile_flags$)'`。`bb.*` 只在 `tests/cpu/build_baseline/`，是构建基线测试件，不是引擎模块：`bb.smoke` 跨 TU 链接，`bb.version` 核对 §6 版本元数据，`bb.fp_env` 核对 §5 运行时前提及其反例，`bb.contract.strict` / `bb.contract.fast_control` 为收缩探针的正负对照。`tools.check_compile_flags` 对编译选项检查器执行合成命令正反回归；`tools.check_repo` 测试仓库检查器，仓库纪律仍按 AGENTS.md 工作流独立检查，不由 CTest 替代。
- **PLATFORM**（[D0063](../plan/decisions/d0063-cpu-threadpool-contract.md)）：`-R '^platform\.'`。`platform.cpu_thread_pool` / `.fork`（`df_platform_pool_test`，经 `--wrap=pthread_create/join`）验收池复用、detached 默认属性、`EAGAIN` 回退、对齐分片、嵌套与并发串行降级、异常升序重抛、16 态 MXCSR、亲和与 `fork` 安全；`platform.cpu_parallel.parity` 与 `.runner`（标 `golden`，ASan 下用 `--workers 1,3,4,7`）按 [MODEL §4](MODEL.md#4-精确性链条) 直接对照 C++ scalar 关/开逐位一致，进入全部 scope。
- **QUANT**（[QUANT](QUANT.md)）：`-R '^(quant\.(formats|codec|dequant|compute|fp8_compute|fp8_dot|act_quant|fp4_act_quant|linear|fp8_linear)(\.|$)'`。参照 `tests/quant/test_{formats,compute,fp8_compute,act_quant,fp4_act_quant,fp8_linear}.py`；生产驱动 `tests/quant/test_<组件>_parity.py --exe <build>/tests/quant/df_quant_exec --suite <suite>`，FP4 激活量化与 FP8 线性层为 `test_<组件>_scalar.py` 配各自 `df_<组件>_exec`。生产测试进入 `cpu-asan`。真实权重由 §7.7 的各 spec 经 FFN 间接覆盖。
- **FFN**（[FFN](FFN.md)）：`-R '^(quant\.(swiglu|expert|shared_expert)|core\.(router|moe|full_moe|ffn))(\.|$)'`。参照 `tests/quant/test_{expert,shared_expert}.py`、`tests/core/test_{router,moe,full_moe,ffn}.py`，`test_router_expert.py --exe <df_quant_exec>` 把合成路由接入专家执行器。生产驱动：SwiGLU / 专家 / 共享专家用 `df_quant_exec`（进入 `cpu-asan`），`test_router_parity.py` 与 `test_moe_scalar.py` 用 `df_core_exec`（`--suite combination` 另需 `--expert-exe <df_quant_exec>`），完整 MoE 与 FFN 子层用 `df_full_moe_exec`、`df_ffn_exec`（进入 `cpu-asan-core`）。`quant.swiglu.parity` 默认环境穷举全部 BF16 gate 编码。真实权重入口见 §7.7 的 `two_layer_forward`、`ratio1_full_block` 与 `ratio1_reuse_block`。
- **ATTENTION**（[ATTENTION](ATTENTION.md)）：`-R '^(attn\.|core\.(attention|bf16_grouped|rope))' -E 'engram|sublayer'`。参照 `tests/core/test_{attention_projection,attention_output_projection,bf16_grouped_linear,rope}.py` 与 `tests/attn/test_<组件>.py`；生产驱动 `test_<组件>_scalar.py --suite all --exe <debug> --exe <release> --exe <asan> --asan-exe <asan> --asan-preload <libasan.so> [--json] [--artifacts <new dir>]`（`--suite` 常见 `parity|environment`，稀疏注意力另有 `math`，两个子层只有 `parity`；`src/core` 组件只有 `parity` 与 `environment`），生产与合成 checkpoint 测试进入 `cpu-asan-core`。真实权重由 §7.7 的 `two_layer_forward`（SWA）、`ratio2_full_reuse` 与 `ratio1_runtime_chain` 覆盖。
- **BLOCK**（[BLOCK](BLOCK.md)）：`-R '^(block\.|core\.mhc|attn\.(engram|[a-z0-9_]*sublayer))'`。参照 `tests/core/test_mhc{,_wiring}.py`、`tests/attn/test_{engram,swa_sublayer,ratio1_attention_sublayer,ratio1_reuse_attention_sublayer}.py` 与 `tests/block/test_<组件>.py`（含 `test_decoder_group.py`）；生产驱动 `test_<组件>_scalar.py --exe <exec> --suite <suite>`（`test_mhc_scalar.py` 用 `df_mhc_exec`）。`swa_block`、`layer1_block`、`two_layer_forward` 保留各自的 `consumer`、`contract`、`environment`/`certification` 套件；`DecoderGroupSession` 覆盖固定二十层，以 `block.decoder_group.consumer` 与单套件 `block.decoder_group.contract` 登记；contract 在小形状检查输入拒绝、容量、全部专家描述表复制、127 预填三步窗口滚动、实际选择/池借用身份、Reindex 与末层失败的独立提交和会话失效；consumer 以全模型形状零载荷检查公共头、返回结果与 MXCSR。`EncoderGroupSession` 覆盖固定二十层编码器，以 `block.encoder_group.consumer` / `.contract.*` 登记；`block.encoder_group.{empty,pos127}` 参照、该 consumer/contract 与 `block.encoder_forward.ckpt.{empty,seeded}` 按 CMake 注册处标 `golden`；`block.ratio2_block` 为参照，`.failure` 定向失败原子性。真实权重见 §7.7 `encoder_forward`。旧 ratio-1 Full / Reuse Block 的公共 consumer/contract 已内收，Full Block 保留 `scalar.parity`、`scalar.contract` 与真实权重入口，Reuse Block 保留 Python 组合参照与四层组真实权重入口。以上进入 `cpu-asan-core`。生产二十层数值 parity 由 `block.decoder_forward.ckpt.{empty,seeded,reindex513}` 登记，共享原四层执行器；真实权重入口见 §7.7 的 `two_layer_forward`、`ratio1_full_block`、`ratio1_reuse_block` 与 `decoder_forward`（layer.20→25 六层链）。

模型定向入口为 `-R '^block\.model_(io|forward)(\.|$)'`：首尾 parity / 八模式 environment、薄 ref 接线、完整模型空历史两步 parity、公共 consumer/contract 与合成 `model_io.ckpt`。模型长测标 `golden`；ASan 配置由 CMake 生成 C++ 启动包装，预载仅作用于 C++，Python/CTest 保持原环境。[代码]

Engram 供行的定向入口为 `-R '^(attn\.engram_lookup\.|attn\.engram\.scalar\.|tools\.engram_tables$)'`。新路径是一组整数 parity 与公共 consumer/contract；`attn.engram_lookup.reference` 验收 Python 选行参照，`tools.engram_tables` 只用标准库检查工件与素数布局。供行、原始行/BF16 及小尺寸消费组合共用 `test_engram_lookup.py`，支持重复 `--exe` 共享参照。ASan 使用 CMake 生成的 C++ 子进程包装。[代码]

P0081/P0086 文本工具的定向入口为 `-R '^tools\.text_codec$'`，依赖见 §2。`tests/tools/test_text_codec.py` 对照官方冻结例的文本/DSML 字节、小词表 token ids、completion 参数语义与 CLI 消费及拒绝输入，不读取模型权重或官方镜像。[代码]

```bash
python3 tools/text_codec.py encode --tokenizer /path/to/tokenizer.json --text '你好' --ids-format csv
python3 tools/text_codec.py chat --tokenizer /path/to/tokenizer.json --messages messages.json \
  --thinking-mode thinking --reasoning-effort high
python3 tools/text_codec.py decode --tokenizer /path/to/tokenizer.json --ids-file ids.json --keep-special-tokens
python3 tools/text_codec.py parse --text-file completion.txt --thinking-mode thinking
python3 tests/tools/test_text_codec.py
ctest --preset cpu-debug -R '^tools\.text_codec$' --output-on-failure --no-tests=error
```

编码/解码的 `--tokenizer` 由调用方指定。`encode` 不自动补 BOS/EOS；`chat` 输入为消息数组或含 `messages` 的对象，支持 system/user/assistant 文本、`reasoning_content`、`wo_eos`、system 的 `tools`、assistant 的 `tool_calls` 与 `role: tool` 文本结果。顶层 `tools` 归入首个 system，无首个 system 时插入空 system；两处同时定义报错。工具定义/调用使用 OpenAI `function` 对象，参数接受对象、JSON 字符串及双重编码，其他 JSON 值按官方规则封装为 `arguments` 参数；支持 `namespace` 与 `namespace::name`。连续工具结果合并为 user 回合，按调用 ID 排序并保留混合文本位置；现有 `text_generate.py --messages` 可直接消费。[代码]

默认 thinking、effort high、丢弃历史推理、添加 BOS 与适用的生成前缀；存在非空工具定义时保留全部历史推理。`--no-drop-thinking` 保留历史推理，`--no-generation-prompt` 关闭末尾生成前缀。effort 接受 1–100 或 low/high/max，遵循官方 `encoding.py` 文本规则。JSON 编码输出可换 `--ids-format csv`；`decode` 默认保留特殊 token，`--skip-special-tokens` 按 tokenizer 工件的特殊标记跳过。文件输入用 `-` 读取标准输入，解码输出不额外添加换行。[代码]

`parse` 无需 tokenizer，输入为生成前缀之后的完整 completion：thinking 模式须含 `</think>`，正文须以 EOS 结束，完整 DSML 调用块可省 EOS；解析前解码须保留特殊 token。输出 JSON 含 `role`、`content`、`reasoning_content` 与 OpenAI `tool_calls`，函数参数为 JSON 字符串，namespace 单列。不生成调用 ID。无参数调用可解析；残缺标签、重复参数、非法非字符串 JSON、尾随内容与错误输入以 CLI 退出码 2 拒绝。多模态与其他未支持消息字段保持拒绝。[代码]

P0089 冻结语料由 [`bench/prompts/manifest.json`](../bench/prompts/manifest.json) 登记：文本（含精确 `Hello world` 字节锚）、代码、多轮聊天、DSML 工具调用、长上下文 needle。`tools.bench_prompts` 核对目录与清单双射、UTF-8、字节数、SHA-256、合成 tokenizer 编解码、thinking 历史省略与 DSML 渲染/解析；人工检查实际上下文 token 数时向驱动传 `--tokenizer <tokenizer.json>`。无模型权重依赖。[代码]

P0088 服务与常驻协议入口：`python3 -m serve.server --runner <df_model_run> --checkpoint <snapshot> --engram-tables <engram_tables.bin> --tokenizer <tokenizer.json> --capacity N [--host 127.0.0.1 --port 8000 --max-queue 4]`，仅依赖 Python 标准库与 §2 的 `tokenizers==0.22.1`，提供 `POST /v1/chat/completions`（非流式/SSE 流式、默认采样按 [MODEL §5](MODEL.md#5-采样建议官方) 设 `temperature=1.0, top_p=0.95`、`reasoning_content`、DSML `tool_calls`、文本 `stop` 截断与取消、队满 HTTP 429）、`GET /v1/models`、`GET /health` 与 `GET /metrics`（JSON/`?format=prometheus`）。SSE 写入超时为 5 s；写失败或静默断连触发取消，请求线程排空 runner 至终态后才释放单序列所有权，无法恢复同步时关闭 runner 并标记 unhealthy；静默断连由独立监视线程检测，取消在模型相邻步之间生效。P0092 另在同服务接入多轮前缀缓存增量续跑（`reset:false` 及 `/metrics` 命中计数）、`POST /v1/messages`（Anthropic Messages API）与自动化 D0062 Tier B2 门禁 `bench/quality_gate.py`。定向入口为 `-R '^(serve\.(unit|anthropic)|tools\.(text_codec|quality_gate|trace_analyze)|artifact\.(sampler\.parity|cli\.smoke|load\.parallel|session_reset_init|model_trace|serve_stdio\.(protocol|cancel_cli)|model_runner\.test_shape))$'`；全部 `artifact.*` 进入 `cpu-asan-core`。[代码]

### 7.6 构建期生成物

- `df_quant` 构建时运行 `tools/gen_silu_table.py`，在 `build/<preset>/generated/df/quant/silu_table.h` 生成 65,536 项私有 BF16→SiLU 表；`gen_silu_table.py`、`ref/expert.py`、`ref/formats.py` 变化时重新生成。生成器只依赖标准库与 `ref/`，校验固定 little-endian 表字节的 SHA-256，摘要不符或任一码点无法认证时构建失败。生成头不入库，运行时不加载 Python 或表文件。[D][代码]
- 版本头 `df/version_info.h` 见 §6。
- Engram 三表由 `tools/gen_engram_tables.py` 离线生成，运行时仅依赖二进制工件；生成环境固定 `numpy==2.2.6`、`tokenizers==0.22.1`。manifest 记录 tokenizer/config/工具版本与 SHA-256、依赖版本、工件 hash 和仓库版本。生成物存 `build/` 或工件目录。三表完整官方规则核对在生成器或输入变化时运行一次，普通 CTest 使用定向向量。[代码]

```bash
python3 tools/gen_engram_tables.py --tokenizer third_party/reference/tokenizer.json \
  --config third_party/reference/inference/config.json --output build/engram_tables.bin
python3 tests/tools/test_engram_tables.py --official \
  --output build/engram_tables.bin --evidence build/engram-tables-check.json
```

第二条以官方纯函数作离线仲裁：AST 提取映射/乘子/素数布局，NumPy 承载整数张量，镜像不参与构建。[代码]

### 7.7 真实 checkpoint 离线验证

真实权重验证不进 CTest，依赖本机 HF 快照（约 510 GB）；`<snapshot>` 为快照目录，本机为 `/mnt/pfs/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash/snapshots/2cba9e42aa026125f3ed06c6d98c1db82f7ca027`。在仓库根目录执行，源码目录外运行时脚本、快照、执行器与报告均用绝对路径。[代码][实测]

**清点**（MODEL §2 的 [ckpt] 事实来源）：

```bash
python3 tools/ckpt_inventory.py <snapshot> --json build/ckpt.json --inventory build/ckpt.tsv
python3 tools/ckpt_inventory.py <snapshot> --scan --jobs 96 --progress --json build/ckpt-scan.json
```

第一条核对配置文件与镜像逐字节相同、shard 结构、index 与独立预期；第二条另做全量编码扫描，读完全部载荷，`--jobs` 按可用核心设置。结构规则 pin 于 `huggingface/safetensors@e246a256`；预期只由 `third_party/reference/inference/config.json` 与官方构造代码生成，每条规则的源码行号随 TSV 输出。工具仅依赖标准库，要求小端主机，码点分类经 `ref/formats`。结果归档于 [MODEL §2](MODEL.md#2-结构与格式)。[代码][实测]

**数值对照**：`tools/ckpt_check.py` 按 spec 运行，spec 在 `tools/ckpt_specs/`，共享库为 `tools/ckpt_lib.py`：

```bash
python3 tools/ckpt_check.py <spec> --checkpoint <snapshot> --exe <ckpt exec> [--exe <ckpt exec>] [--steps N] [--report <json>] [--workdir <dir>]
```

| spec | 层 | 执行器 | 默认步数 |
| --- | --- | --- | --- |
| `two_layer_forward` | layer.0 SWA Block → layer.1 Engram Block | `df_two_layer_forward_ckpt_exec` | 1（固定 position 65） |
| `ratio2_full_reuse` | layer.2 ratio-2 Full runtime 发布 → layer.3 Reuse | `df_reuse_compressed_attention_ckpt_exec` | 5（执行器要求奇数且 5～63） |
| `ratio1_full_block` | layer.20 ratio-1 Full Block | `df_ratio1_block_ckpt_exec` | 1 |
| `ratio1_reuse_block` | layer.20 Full Block → layer.21/22/23 Reuse Block | `df_ratio1_reuse_block_ckpt_exec` | 1 |
| `ratio1_runtime_chain` | layer.20 Full → layer.24 Reindex → layer.25 Reuse runtime | `df_ratio1_reuse_attention_runtime_ckpt_exec` | 1 |
| `decoder_forward` | layer.20→25 完整 Block，含 Full / Reindex / Reuse | `df_ratio1_reuse_block_ckpt_exec` | 1 |
| `encoder_forward` | layer.14 Engram → ratio-2 Full Block → layer.15 Reuse Block；合成全 20 层空 5 步/127 预填 3 步 | `df_encoder_forward_ckpt_exec` | 3 |
| `model_io` | embedding 代表行 → 人工 residual/pre 的最终 hc_pre / norm / 128 个分散 head 行 | `df_model_io_ckpt_exec` | 1 |
| `engram_lookup` | token→层 1/14 行号、原始码/scale 与 BF16 反量化 | `df_engram_lookup_exec` | 5 |
| `model_runner` | 真实 token → 自动供行 → 完整主干 → 全词表 logits | `df_model_run` | 3（首步数值对照，后两步贪心回喂） |

`engram_lookup` 的 `--workdir` 先放入 §7.6 生成的 `engram_tables.bin`；spec 从 index 绑定两层码/scale 张量，只读取固定短序列的选中行，报告记录行载荷字节数和三表工件 hash。数值消费组合复用小尺寸 parity。[代码]

`model_runner` 使用含 §7.6 生成依赖的 Python 环境与持久 `--workdir`；真实三表与当前固定 tokenizer/config 的生成结果逐字节核对。首步参照按层构建参数，组 metadata 检查可暂存整组权重；head 分块覆盖完整词表。首步 logits 工件记录参照源码、输入与权重分片指纹，相同来源可复用；每次仍运行 C++ 并比较。源码指纹覆盖 `ref/` 与 `tools/` 的 Python 文件，任一变化均使旧工件失效并重算；文本基线不调用该参照入口。`artifact.model_runner.test_shape` 用生产加载入口的小尺寸夹具对照两个 prompt token 与两次回喂的全部四步；同夹具经文本入口比较输入/输出 token、解码文本及完整 logits；计时关闭/开启与投影行并行开启三种消费共享同一份参照。三种消费使用各自的输出路径并发运行。小尺寸执行器与生产运行器共用 CLI、metrics 与步循环，逐步检查全部层的组件覆盖、输入/输出投影计数及独占时间和。[代码]（P0083/P0085）

- `artifact.model_runner.test_shape` 与 `block.model_forward.parity` 的合成 Python 参照可使用 `DF_TEST_REF_CACHE_DIR`，CTest 默认指向 `build/<preset>/test_cache/`。缓存键覆盖 `ref/`、`tools/`、夹具 Python 源、合成 checkpoint（常规文件全字节，稀疏大文件按数据区间与总长）及额外材料、布局和 token 参数；校验内容摘要，原子替换文件。直接执行驱动时传 `--no-ref-cache` 或不设置缓存目录可强制重算；每次均实时执行并比较 C++，不缓存 C++ 输出。`tools.ref_cache` 检查失效、损坏重算与并发发布，不替代这两项数值 parity。[D][代码]
- spec 先按 index 与 shard 头部绑定张量（名称、dtype、shape 须与布局一致），只读所需区间，不修改 checkpoint；wo_a 由执行器转换为 BF16 后以 `ref/dequant` 分带复算。同一输入只计算一次参照，供多个 `--exe` 与普通 / trace 模式共享，逐字段位级比较（hidden 等字段按 spec 用 NaN 类比较）。
- 报告记录 `version`、`git_sha`、`dirty`（仅已跟踪文件）、步数、形状、比较元素数与墙钟；`model_io` 另记录抽样行号和子集贪心范围，按行读取首尾载荷。报告属生成物，不入库。退出码 0 为通过，1 为失败。参照含完整专家表的 spec 以 bytes 承载 FP4 权重，避免整数展开耗尽内存。
- `ratio1_reuse_block` 的 CTest 合成检查使用 `TEST_SHAPE`、3 步与 position 127 预填，检查四层窗口滚动；`decoder_forward` 用全部二十层，空历史与 position 127 测试专用预填各连续 3 步，逐层对照残差、pre、current KV、窗口、选择与共享前缀，并以 position 513 的六层单步材料区分 Full 与 Reindex 选择。两者真实权重对照均从空状态、position 0 开始，默认 1 步。
- 成本：昂贵离线验收，不计入日常增量，不作性能结论。ENV-A 实测（引擎 0.1.69，5 个 spec 并行、各一个 Release 执行器）：`ratio1_runtime_chain` 1 步 1,748 s、峰值 RSS 8.1 GiB；`ratio1_full_block` 1 步 2,524 s、12.7 GiB；`ratio1_reuse_block` 1 步 3,090 s、15.2 GiB；`ratio2_full_reuse` 5 步 4,811 s、6.3 GiB；`two_layer_forward` 1 步 5,599 s、26.7 GiB。耗时主要在 Python 参照。该 `ratio1_reuse_block` 数值是 layer.20 Full runtime → layer.21 Reuse Block 两层协议的历史测量，不适用于当前四层链。四层链的数值对照报告见工作项证据，不将参照重算耗时作为引擎性能。[实测]
