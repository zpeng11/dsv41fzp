# BUILD.md — CPU-only 构建与测试契约

本页归档 C++ 构建契约、操作命令与支持环境。选择理由见 [D0005](../plan/decisions/d0005-cpu-build-toolchain.md) 与 [D0007](../plan/decisions/d0007-quant-integer-dequant.md)（`cpu-asan`），构建基线证据见 [P0009](../plan/p0009-cpu-cpp-build-baseline.md)；数值入口的状态与验收证据由 [STATUS](../plan/STATUS.md) 路由，规格见各契约页。

**来源标记**：**[D]** D0005/D0007/D0013/D0016/D0017/D0018/D0019 决策 · **[代码]** 本仓构建文件（`CMakeLists.txt`、`CMakePresets.json`、`cmake/`、`tests/CMakeLists.txt`）· **[实测]** 下述支持环境中的实测结果。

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
python3 -m pip install cmake ninja
```

换用其他 conda 环境即换用其中的工具版本，须重新验证后才扩展本页支持声明。[D]

## 3. 命令

在仓库根目录执行；二进制目录为 `build/<preset>`（已 git-ignore）。源码目录内直接构建会在 configure 时被拒绝，但 CMake 在拒绝前已写入 `CMakeCache.txt` 与 `CMakeFiles/`，须手动删除。[代码][实测]

```bash
cmake --preset cpu-debug
cmake --build --preset cpu-debug
ctest --preset cpu-debug
```

Release 将三处 `cpu-debug` 换为 `cpu-release`。从其他目录运行测试用 `ctest --test-dir <repo>/build/<preset>`。[实测] 不启用 CUDA 语言，不需要 GPU、Torch/TileLang 或模型权重。[代码][实测]

越界与未定义行为检查配置把三处换为 `cpu-asan`：Debug，`DF_SANITIZE=ON`、`DF_TEST_SCOPE=quant`，只构建 quant 生产库与测试执行器，只注册 quant C++ 测试与其编译选项检查。测试 preset 设 `ASAN_OPTIONS=detect_leaks=1:halt_on_error=1:exitcode=86` 与 `UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1`，任何 sanitizer 报告使对应测试失败。依赖 GCC 自带的 libasan/libubsan，实测于 §1 的 GCC 15.2.0；工具链缺这些库时构建失败，不 skip。注错检出证据见 [P0010](../plan/p0010-quant-scalar-baseline.md)。[D][代码][实测]

## 4. target 契约

选项按 target 施加，不经全局 `CMAKE_CXX_FLAGS`、`include_directories` 或全仓 `-march` 传递；`CMAKE_CXX_EXTENSIONS` 关闭。[D][代码]

| 名称 | 类型 | 作用 |
| --- | --- | --- |
| `df_cxx_baseline` | INTERFACE | C++20（`-std=c++20`，无 GNU 扩展），`-Wall -Wextra -Wpedantic`；不开 `-Werror`，不禁用 exceptions/RTTI |
| `df_strict_fp` | INTERFACE | `-fno-fast-math -ffp-contract=off`；Debug 与 Release 均生效，数值 target 显式链接 |
| `df_use_version_info(<target>)` | 函数 | 使 target 依赖版本刷新步骤并可包含 `df/version_info.h`；该头只应被单个 TU 包含 |
| `df_sanitize` | INTERFACE | `DF_SANITIZE=ON` 时带 `-fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer`（编译与链接），否则为空；挂到 quant/core 生产库、对应执行器与公共消费者 |
| `df_quant` | STATIC | 生产 quant 库（`src/quant`），公共头根为 `include/`，向消费者只传播 C++20；私有链接 `df_cxx_baseline`、`df_strict_fp`、`df_sanitize` |
| `df_core` | STATIC | 主干 router、routed 分支、完整 MoE、mHC/RMSNorm、FFN 子层及注意力前后投影 scalar（`src/core`），公共头根为 `include/`，向消费者传播 C++20；私有链接 `df_quant` 与上述 baseline/strict/sanitize；quant-only scope 不构建 |
| `df_attn` | STATIC | 单 query 无状态稀疏注意力、纯 SWA 单步组合、ratio-2 Compressor、主 KV/索引 K 双路压缩行、单 query Full Indexer、显式双路历史上的压缩注意力主体及单序列跨步编排 scalar（`src/attn`），公共头根为 `include/`，向消费者传播 C++20；私有链接 `df_core`、`df_quant` 与上述 baseline/strict/sanitize；正常与 core scope 构建，quant-only 不构建 |
| `df_block` | STATIC | layer.0 纯 SWA Block、layer.1 完整层、固定双层连续前向及 ratio-1 Full 完整 Block scalar（`src/block`），公共头根为 `include/`，向消费者传播 C++20；链接 `df_attn`、`df_core`、`df_quant`，私有链接 baseline/strict/sanitize；正常与 core scope 构建，quant-only 不构建，不引入反向依赖 |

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

P0056 生产增量构建 `df_reindex_indexer_{exec,consumer,contract}`，CTest 精确选择 `^attn\.reindex_indexer\.scalar\.`；Debug/Release/core ASan+UBSan 分离构建目录及编译选项检查覆盖新目标。共享上级对照命令为 `python3 tests/attn/test_reindex_indexer_scalar.py --exe <Debug exe> --exe <Release exe> --exe <core ASan exe> --asan-exe <exact core ASan exe> --asan-preload <libasan.so> --suite all --json --artifacts <new directory>`；同输入仅求一份新参照供普通/trace 及各执行器复用。支持 `--suite all|parity|contract|harness`、重复 `--case`；错误、skip、无匹配、非预期 stderr 或身份漂移非零。ASan 仅定向指定 C++ 子进程，直接 ASan consumer/contract 用 `LD_PRELOAD=<g++ -print-file-name=libasan.so>` 及既有 ASAN/UBSAN 选项，不整体预载 Python/编译器。[代码]

P0056 实际源码变体入口为 `python3 tests/attn/reindex_indexer_sensitivity.py --exe <Release exe> --build <Release build dir> --report <new report> --artifacts <new directory> [--case <mutation>]`，仅临时副本编译；正确基线和错误变体均须实际成功求值，正式输出或指定接缝差异才计检出。报告保存原始请求/退出/stdout/stderr、编译及源码/fixture/配置/执行器身份；编译/崩溃/拒绝不算数值检出。Full 私有共核心提取只补 Full/candidate 受影响 C++ 消费/合同/环境及选定数值直接回归，不复跑已审参照、旧长证明或 checkpoint；失败只定向补证。契约与接口只归 [REINDEX_INDEXER §4](REINDEX_INDEXER.md#4-c-接口存储与交付)，覆盖只归 MODEL §4，成本/证据与人工关口归 P0056。[代码]

P0056 checkpoint 增量只构建 `df_reindex_indexer_ckpt_exec`，CTest 精确选择 `^attn\.reindex_indexer\.ckpt$`；三配置集中执行 `python3 tests/tools/test_ckpt_reindex_indexer.py --exe <Debug exe> --exe <Release exe> --exe <core ASan exe> --asan-exe <exact core ASan exe> --asan-preload <libasan.so> --suite all --json --artifacts <new directory>`，一次新增组合期望共享普通/trace 和全部执行器。支持 `--suite all|binding|composition|contract|harness` 与重复 `--case`；无匹配/error/skip 非零，失败只定向补证。ASan 环境仅传给指定 C++ 子进程，父 Python 不带 sanitizer 环境；合成绑定不依赖真实权重。[代码]

P0056 真实离线入口为 `PYTHONDONTWRITEBYTECODE=1 python3 <repo>/tools/ckpt_reindex_indexer.py <snapshot> --exe <checkpoint executor> [--exe <another executor>] --reference <repo>/third_party/reference --steps 5 --stage formal --json <new report path> --artifacts <new directory>`；steps 接受 5..63，formal 要求已提交干净检出与完整模型形状，CLI 默认 worktree 仅产非正式证据。同快照源十/消费六张量有界读取，两个独立人工输入驱动各执行器自己的正式行、历史、源池及本层 qr/Reindex；一次新组合参照共享全部普通/trace，不拼旧报告。`run(..., executor_env={absolute_executor_path: environment})` 只向精确执行器传环境；缺材料、短读、绑定/协议/执行器/身份故障非零、不 skip，报告和原始字节独占落在快照外。合成与审阅稳定后才集中真实运行，不进 CTest；绑定只归 [REINDEX_INDEXER §5](REINDEX_INDEXER.md#5-layer20layer24-真实绑定与知识路由)，覆盖只归 MODEL §4，成本与人工关口归 P0056。[代码]

P0054 checkpoint 增量只构建 `df_reuse_compressed_attention_ckpt_exec`，CTest 精确选择 `^attn\.reuse_compressed_attention\.ckpt$`；三配置集中运行一次 `tests/tools/test_ckpt_reuse_compressed_attention.py --exe <Debug exe> --exe <Release exe> --exe <core ASan exe> --asan-exe <same core ASan exe> --asan-preload <libasan.so> --json --artifacts <new directory>`，避免每配置重复参照。支持 `--suite all|binding|composition|contract|harness`、重复 `--case`；无匹配/error/skip 非零，失败修复只定向补证。sanitizer 环境只经指定 C++ 子进程传递，父 Python 不设置 `LD_PRELOAD`、`ASAN_OPTIONS` 或 `UBSAN_OPTIONS`。[代码]

P0054 真实离线入口为 `PYTHONDONTWRITEBYTECODE=1 python3 <repo>/tools/ckpt_reuse_compressed_attention.py <snapshot> --exe <checkpoint executor> [--exe <another executor>] --reference <repo>/third_party/reference --steps 5 --stage formal --json <new report path>`；steps 只接受 5..63 奇数。formal 要求已提交干净检出和完整模型形状，`--stage worktree` 仅产非正式证据；报告独占且在快照外。两份 wo_a 转换完整独立核验后，一次新 Full 发布/Reuse 组合参照共享全部执行器普通/trace；两条输入分开记录，不将源 hidden 当消费者激活。`run(..., executor_env={absolute_executor_path: environment})` 仅向精确 C++ 执行器传环境并保留完整 override。合成及静态审阅稳定后才集中真实运行，不进 CTest；绑定/交接契约只见 [REUSE_COMPRESSED_ATTENTION §5](REUSE_COMPRESSED_ATTENTION.md#5-layer2layer3-真实绑定与知识路由)，覆盖只归 MODEL §4，证据、成本及人工关口归 P0054。[代码]

P0053 生产增量构建 `df_compressed_attention_runtime_{exec,consumer,contract}`，精确选择 `^attn\.compressed_attention_runtime\.scalar\.`；Debug/Release/core ASan+UBSan 分离构建目录，编译选项检查覆盖新目标。`test_compressed_attention_runtime_scalar.py` 支持重复 `--exe`，同输入一次上级 trace 供普通/trace 和全部执行器复用；`--asan-exe <exact executor>` 配 `--asan-preload <library>` 只预载指定 C++ 子进程，直接 ASan C++ 命令设置 `LD_PRELOAD=<g++ -print-file-name=libasan.so>`，不整体预载 Python/编译器。实际源码变体入口为 `tests/attn/compressed_attention_runtime_sensitivity.py --exe <Release executor> --build <Release build dir> --report <new path> [--case <mutation>]`，只在临时副本编译，报告保存原始编译/执行 rc/stdout/stderr；完成求值后的定向正式状态差异才计数值检出。私有预检/分段行接缝只补受影响 Compressor、双路行、Indexer、Attention 的 C++ 消费/合同/环境及选定数值直接回归，不重跑已审参照或旧长证明；证据、成本和人工关口归 P0053。[代码]

P0053 checkpoint 增量只构建 `df_compressed_attention_runtime_ckpt_exec`，精确选择 `^attn\.compressed_attention_runtime\.ckpt$`；离线入口为 `PYTHONDONTWRITEBYTECODE=1 python3 <repo>/tools/ckpt_compressed_attention_runtime.py <snapshot> --exe <checkpoint executor> [--exe <another executor>] --reference <repo>/third_party/reference --steps 5 --stage formal --json <new report path>`。steps 只接受 5..63 奇数；formal 要求已提交干净检出，`--stage worktree` 仅产非正式证据。绑定/转换责任沿下方 P0052 入口，新运行时自己提交状态和窗口，报告逐步保存完整有效状态、正式输出与最小 trace；一次新运行时参照共享所有模式及执行器。ASan 定向 `executor_env` 沿本节规则，真实运行不进 CTest；契约见 COMPRESSED_ATTENTION_RUNTIME §5，覆盖只归 MODEL §4，证据、增量成本与人工关口归 P0053。[代码]

P0052 生产增量构建 `df_compressed_attention_{exec,consumer,contract}`，选择 `^attn\.compressed_attention\.scalar\.` 与对应编译选项检查；Debug/Release/core ASan+UBSan 在分离目录构建。Python 驱动以重复 `--exe` 共享同输入的一次上级 trace 参照，普通期望从同次 output 取得；`--asan-exe <exact executor>` 配 `--asan-preload <library>` 只预载指定 C++ 子进程，直接 ASan C++ 命令设置 `LD_PRELOAD=<g++ -print-file-name=libasan.so>`，不整体预载 Python/编译器。实际源码变体入口为 `tests/attn/compressed_attention_sensitivity.py --exe <Release executor> --build <Release build dir> --report <new path> [--case <mutation>]`，仅临时编译真实源码副本；原始进程 rc/stdout/stderr 保留，完成求值后定向字段差异才计检出。生产私有 qr 结果与小尺寸 RoPE 接缝只补受影响的投影/RoPE 公共消费、合同/环境及选定数值回归，不重跑已审参照、旧全量或旧频率/三角证明；成本与有效窗口归 P0052。[代码]

P0052 checkpoint 增量只构建 `df_compressed_attention_ckpt_exec`，精确选择 `^attn\.compressed_attention\.ckpt$`；真实离线入口为 `PYTHONDONTWRITEBYTECODE=1 python3 <repo>/tools/ckpt_compressed_attention.py <snapshot> --exe <checkpoint executor> [--exe <another executor>] --reference <repo>/third_party/reference --steps 5 --stage formal --json <new report path>`。steps 只接受 5..63 的奇数，固定 layer.2 与完整模型形状；formal 要求已提交干净检出，`--stage worktree` 仅产非正式证据。二十一张量同快照有界读取，wo_a 一次转换、经既有反量化参照全量核验；Python 与各 C++ 普通/trace 分别从空状态实际执行上游至 hidden/current，一次新逐步参照供全部执行器复用。ASan 定向环境沿本节的 `run(..., executor_env=...)`，不整体预载 Python。真实运行不进 CTest；缺材料、绑定/协议/执行器/身份故障非零、不 skip，报告独占且在快照外，保存原始退出/stdout/stderr 与运行工件身份。契约见 COMPRESSED_ATTENTION §5，覆盖见 MODEL §4，成本、证据及人工关口归 P0052。[代码]

P0051 真实离线入口为 `PYTHONDONTWRITEBYTECODE=1 python3 <repo>/tools/ckpt_full_indexer.py <snapshot> --exe <checkpoint executor> [--exe <another executor>] --reference <repo>/third_party/reference --steps 5 --stage formal --json <new report path>`；formal 要求已提交干净检出，`--stage worktree` 仅产非正式证据。十一张量同快照有界读取，实际 Compressor 状态/latent 经双路行形成历史，只有末步通过正式 wq_a/RMSNorm 生成 qr 并检索；一次新组合参照供普通/trace 和多执行器复用，不拼旧报告。ASan 定向环境使用工具 `run(..., executor_env={absolute_executor_path: environment})`，不预载 Python。缺材料、绑定/协议/执行器/身份故障非零、不 skip，报告目标独占且位于快照外，保存原始退出/stdout/stderr 字节。真实运行不进 CTest，只在合成与审阅稳定后集中执行；契约见 INDEXER §5、证据及人工关口归 P0051。[代码]

P0051 生产增量仅构建 `df_full_indexer_{exec,consumer,contract}`，选择 `^attn\.full_indexer\.scalar\.` 及对应编译选项检查；checkpoint 另构建 `df_full_indexer_ckpt_exec` 并选 `^attn\.full_indexer\.ckpt$`，不重跑已审参照。Debug/Release/core ASan+UBSan 在分离目录并行，Python 驱动以重复 `--exe` 共享同输入的一次新 trace 参照，普通结果从同次 output 取得。ASan 直接 C++ 命令用 `LD_PRELOAD=<g++ -print-file-name=libasan.so>`，Python 仅用配对 `--asan-exe <exact executor> --asan-preload <library>` 定向子进程，不整体预载。实际源码变体入口为 `tests/attn/full_indexer_sensitivity.py --exe <Release executor> --build <Release build dir> --report <new path> [--case <mutation>]`，临时编译真实源码，只计完成求值后的差异；原始证据和日志限定归 P0051。[代码]

P0050 生产增量构建 `df_compressed_kv_{exec,consumer,contract}`，选择 `^attn\.compressed_kv\.scalar\.`；checkpoint 另构建 `df_compressed_kv_ckpt_exec` 并选 `^attn\.compressed_kv\.ckpt$`。三配置独立构建目录可并行，Python 驱动以重复 `--exe` 共用一次上级参照期望。ASan 预载沿用本节的 C++ 子进程定向方式，配对 `--asan-exe <exact executor path> --asan-preload <path>`，不预载 Python/CTest/编译器。实际源码变体入口为 `tests/attn/compressed_kv_sensitivity.py --exe <Release executor> --build <Release build dir> --report <new path> [--case <mutation>]`；仅临时副本编译，已有报告拒绝覆盖，完成求值后数值/接缝差异才计检出。RoPE 私有共核心改动只补直接受影响的生产消费/合同/环境与选定正逆旋转对照，不重跑旧频率/三角证明或已审独立参照；具体证据及成本归 P0050。[代码]

P0050 真实离线入口为 `PYTHONDONTWRITEBYTECODE=1 python3 <repo>/tools/ckpt_compressed_kv.py <snapshot> --exe <checkpoint executor> [--exe <another executor>] --reference <repo>/third_party/reference --steps 5 --json <new report path>`。新进程从源码加载复用 helper 与参照，拒绝预加载；五张量有界读取、实际状态/latent 连续传递，一次新组合参照供普通/trace 及多执行器复用。默认 formal 要求已提交干净检出；`--stage worktree` 仅为非正式证据，报告在 checkpoint 外独占创建，故障非零、不 skip，原始退出/stdout/stderr 保留。ASan 定向环境用 `run(..., executor_env={absolute_executor_path: environment})`，不预载 Python；真实运行不进 CTest，仅在新增合成及审阅稳定后集中执行，不重跑旧真实验收。完整契约见 COMPRESSED_KV §5，覆盖归 MODEL §4、证据及人工关口归 P0050。[代码]

P0049 生产及 checkpoint 增量只构建 `df_compressor_exec df_compressor_consumer df_compressor_contract df_compressor_ckpt_exec`，执行下表新增 scalar、checkpoint 入口及对应编译选项检查；三配置可在分离构建目录并行。ASan 预载仅作用 C++ 子进程：直接 consumer/contract 设置 `LD_PRELOAD=<g++ -print-file-name=libasan.so>`；Python 驱动配对使用 `--asan-preload <path> --asan-exe <exact executor path>`，不对 Python/CTest/编译器整体预载。真实源码变体入口为 `tests/attn/compressor_sensitivity.py --exe <Release executor> --build <Release build dir> --report <path>`，仅在临时源码副本编译，完成求值后的数值差异才算检出，不按配置重复编译变体。[代码]

真实绑定入口为 `python3 tools/ckpt_compressor.py <snapshot> --exe <checkpoint executor> [--exe <another executor>] --reference third_party/reference --steps 5 --json <new report path>`；默认 formal 要求已提交干净检出，`--stage worktree` 明确只产非正式证据，报告目标须不存在且位于 checkpoint 外。多执行器复用一次新逐步参照，普通/trace 均传递实际返回状态；ASan 的定向环境可由工具 `run(..., executor_env={absolute_executor_path: environment})` 提供，不预载 Python。缺材料、脏树、身份漂移、非零退出、非空 stderr 或协议/数值不符均失败；原始输出字节与实际退出码保存在报告，不 skip。契约及边界见 COMPRESSOR §5，证据与成本审议归 P0049。[代码]

CTest 统一入口注册以下测试，任一失败使 `ctest` 非零退出；Python 测试经 configure 时确定的解释器绝对路径运行，并设 `PYTHONDONTWRITEBYTECODE=1`，不在源码树留下缓存。[代码][实测]

P0048 生产增量只构建 `df_fp4_act_quant_exec df_fp4_act_quant_consumer df_fp4_act_quant_contract`，精确选择 `^quant\.fp4_act_quant\.scalar\.`（不含已审独立参照）；编译选项检查沿用正常/quant sanitizer 对应 profile。系统预载库抢占 ASan 顺序时，直接 C++ 消费/合同命令设置 `LD_PRELOAD=<g++ -print-file-name=libasan.so 的结果>`；Python scalar 驱动用 `--asan-preload <path>`，只把预载传给 C++ 执行器子进程，不给 Python/CTest/编译器整体预载。真实生产变体检查为 `tests/quant/fp4_act_quant_sensitivity.py --exe <Release executor> --library <Release libdf_quant.a> [--report <path>]`，仅在临时源码副本编译并比较，不改工作树；不为每配置重复编译变体。[代码]

| 测试 | 内容 |
| --- | --- |
| `bb.smoke` | 静态库与消费者跨 TU 链接 |
| `bb.version` | 二进制报告的版本、SHA、dirty 与当前工作树一致 |
| `bb.fp_env` | §5 运行时前提及其反例 |
| `bb.contract.strict` / `bb.contract.fast_control` | 严格 target 不收缩；`-ffp-contract=fast` 对照版须收缩，证明探针敏感 |
| `bb.compile_flags` | 从 `compile_commands.json` 验证严格选项只出现在应有的 target（含 `df_quant`，不含其执行器），全部 target 无 fast-math、`-march` 与 `-fsanitize` |
| `quant.formats` | `tests/quant/test_formats.py` |
| `quant.fp4_act_quant` | `tests/quant/test_fp4_act_quant.py`：固定双配置 FP4 参照、独立数值/重建期望、错误检出、合同及 MXCSR；契约见 [FP4_ACTQUANT](FP4_ACTQUANT.md)。支持任意 cwd、`--suite all\|numeric\|sensitivity\|contract\|environment` 和重复 `--case`；error/skip/无匹配非零。仅正常 Debug/Release 注册同一 Python 入口，两个 sanitizer scope 不注册；证据归 P0048。 |
| `quant.fp4_act_quant.scalar.*` | P0048 公共消费、合同/环境与 `test_fp4_act_quant_scalar.py` 的参照对照/协议检查；构建 `df_fp4_act_quant_{exec,consumer,contract}`，正常与既有 quant sanitizer scope 注册。只比较新增范围，不重跑独立参照或旧全量。契约见 FP4_ACTQUANT §4，覆盖归 MODEL §4。 |
| `quant.expert` | `tests/quant/test_expert.py`：独立 SiLU 区间与三矩阵逐阶段期望、错误链反例及环境检查；契约见 [EXPERT](EXPERT.md) |
| `core.router` | `tests/core/test_router.py`：投影、softplus/sqrt、选择及权重的独立阶段期望、定向错误链、输入和环境；契约见 [ROUTER](ROUTER.md) |
| `core.router.expert` | `tests/core/test_router_expert.py`：合成路由编号/权重映射至既有专家普通与 trace 入口，不依赖 checkpoint |
| `core.mhc` | `tests/core/test_mhc.py`：mHC/RMSNorm 独立逐阶段期望、输入与环境契约、数值边界及错误链；契约见 [MHC](MHC.md) |
| `core.mhc.wiring` | `tests/core/test_mhc_wiring.py`：受控子层 Single-Pass 初始/跨层系数传递、实际 pre/Norm 输入与残差混合，以及错误接线数值反例 |
| `quant.fp8_linear` / `core.attention_projection` | `tests/quant/test_fp8_linear.py`、`tests/core/test_attention_projection.py`：矩阵与前投影参照增量；契约见 [COMPUTE §9](COMPUTE.md#9-单-token-fp8-矩阵投影)、[ATTENTION_PROJECTION](ATTENTION_PROJECTION.md) |
| `core.bf16_grouped_linear` / `core.attention_output_projection` | `tests/core/test_bf16_grouped_linear.py`、`tests/core/test_attention_output_projection.py`：BF16 分组归约与输出投影参照、独立期望、布局/边界错误检出和环境检查；契约见 [ATTENTION_PROJECTION §6～§9](ATTENTION_PROJECTION.md#6-输出投影输入分组与输出) |
| `core.rope` | `tests/core/test_rope.py`：模型固定双配置频率与正逆旋转参照、独立认证、完整布局及存储/环境边界；契约见 [ROPE](ROPE.md) |
| `attn.sparse_attention.math` / `attn.sparse_attention` | `tests/attn/test_sparse_attention_math.py`、`tests/attn/test_sparse_attention.py`：固定常量/指数独立认证、分块注意力参照、索引读取、舍入边界及环境检查；契约见 [SPARSE_ATTENTION](SPARSE_ATTENTION.md) |
| `attn.reindex_indexer` | P0056 `tests/attn/test_reindex_indexer.py`：池内消费参照、独立接缝期望、全局槽映射/裁剪、错误求值、正式池共享交接及合同/环境；契约见 [REINDEX_INDEXER §1～§3](REINDEX_INDEXER.md)，覆盖只归 MODEL §4。支持任意 cwd、`--suite all\|new\|numeric\|pool\|fault\|handoff\|contract\|environment`、重复 `--case` 和 `--json`；new 仅数值/池/错误/交接，contract 包含合同/路由/运行失败/环境/harness。error/skip/无匹配非零，每方法记录结果；仅正常 Debug/Release 注册同一 Python 入口，增量一次求值共享配置，失败修复仅定向补证，不进入 sanitizer scope、不构建 C++ 或读取权重。 |
| `attn.ratio1_kv.ckpt` | P0057 `tests/tools/test_ckpt_ratio1_kv.py`：独立四张量合成绑定、选择性分片/字节读取、实际双路正式产物及重建、单参照多执行器复用、身份/协议/故障负控；构建 `df_ratio1_kv_ckpt_exec`，正常与既有 core sanitizer scope 注册。支持重复 `--exe`/`--case`、`--json`、`--artifacts <new directory>`；`--asan-exe` 标记已列入 `--exe` 的精确路径，配 `--asan-preload` 只预载该子进程。任一未匹配/error/skip 非零，合成不读真实权重。离线真实入口为 `tools/ckpt_ratio1_kv.py --checkpoint <snapshot> --exe <exe> [--exe <exe> ...] --steps 5 --stage worktree --report <new json> --artifacts <new directory>`；工具的 `--asan-exe` 可追加并标记子进程，配同一 preload，`--stage formal` 另须完整形状及干净身份窗，不以 worktree 报告替代。契约见 [RATIO1_KV §5](RATIO1_KV.md#5-layer20-真实绑定与知识路由)，覆盖只归 MODEL §4，证据及人工关口归 P0057。 |
| `attn.ratio1_kv.scalar.*` | P0057 公共头消费、联合预检/存储/资源、完整 MXCSR 代表模式及 RoPE 预算验证；构建 `df_ratio1_kv_exec df_ratio1_kv_consumer df_ratio1_kv_contract`，正常与既有 core sanitizer scope 注册七入口。仅运行 `^attn\.ratio1_kv\.scalar\.(consumer\|contract\|environment\|certification)$` 后，一次 `tests/attn/test_ratio1_kv_scalar.py --suite all --json --artifacts <new directory>` 共享三配置上级对照，避免逐配置重算 Python 参照；重复 `--exe`、`--asan-exe` 追加并标记 ASan 执行器，`--asan-preload <library>` 仅预载标记子进程。支持重复 `--case`，任一未匹配/error/skip 非零，默认完整形状仅协议路由；完整形状数值为显式 directed 选项，不纳入默认验收。实际源码变体入口 `tests/attn/ratio1_kv_sensitivity.py --exe <Release exe> --build <Release build> --report <new json> --artifacts <new directory>` 只编译临时副本，以正常完成求值的正式编码差异计检出。契约见 [RATIO1_KV §4](RATIO1_KV.md#4-c-接口存储与整体交付)，覆盖只归 MODEL §4，证据及人工关口归 P0057。 |
| `attn.ratio1_kv` | P0057 `tests/attn/test_ratio1_kv.py`：同源双路行参照、独立接缝/重建期望、错误求值及合同/环境新增验证；契约见 [RATIO1_KV §1～§3](RATIO1_KV.md)，实际覆盖只归 MODEL §4。支持任意 cwd、`--suite all\|combination\|contract\|environment`、重复 `--case`（任一未匹配非零）、`--json` 逐方法状态及 `--summary <new path>` 独占报告；error/skip/空集合非零。仅正常 Debug/Release 注册相同 Python 入口，两个 sanitizer scope 不注册；配置/注册核对后一次新增套件，不构建 C++ 或读取权重；独立干净阶段仅核源码身份并继承已审参照，不逐配置重算。证据与人工关口归 P0057。 |
| `attn.ratio1_attention_runtime.ckpt` | P0061 `tests/tools/test_ckpt_ratio1_attention_runtime.py`：layer.20 二十张量合成绑定/转换、规范空状态连续步进、完整有效状态及正式选择/池/qr、共享参照与身份/协议故障门禁；构建 `df_ratio1_attention_runtime_ckpt_exec`，正常与 core sanitizer scope 注册。集中运行 `python3 -I tests/tools/test_ckpt_ratio1_attention_runtime.py --exe <debug> --exe <release> --exe <asan> --asan-exe <same asan> --asan-preload <libasan> --artifacts <new directory> --json`，重复 `--case` 每个模式串均须命中，error/skip/空集合非零。离线真实入口 `python3 -I tools/ckpt_ratio1_attention_runtime.py --checkpoint <snapshot> --reference <reference root> --exe <debug> --exe <release> --exe <asan> --asan-exe <same asan> --asan-preload <libasan> --steps 5 --stage formal --report <new json> --artifacts <new directory>`；formal 须完整形状、进程首次运行及已提交干净身份窗，worktree 不替代。工具直接传递上一正式状态，不代做追加/滚窗，不执行下游真实链；一次新编排参照及一次 wo_a 转换供全部模式复用。严格 ASAN/UBSAN 选项与预载只给精确标记的 C++ 子进程，父 Python 不预载。报告及工件独占且在 checkpoint 外，环境记录私密0600；外层超时不等同成功，原失败不覆盖，后台窗口须覆盖完整慢参照及六模式。`--executor-source` 不删除必需身份依赖；实际覆盖只归 MODEL §4，证据与人工关口归 P0061。契约见 [RATIO1_ATTENTION_RUNTIME §5](RATIO1_ATTENTION_RUNTIME.md#5-layer20-绑定与知识路由)。 |
| `attn.ratio1_attention_runtime.scalar.*` | P0061 公共完整形状零权重消费、跨步状态/联合预检/存储/资源、完整 MXCSR 与晚失败/认证保护；构建 `df_ratio1_attention_runtime_exec df_ratio1_attention_runtime_consumer df_ratio1_attention_runtime_contract`，正常与 core sanitizer scope 注册七入口。三配置仅运行 `^attn\.ratio1_attention_runtime\.scalar\.(consumer\|contract\|environment\|certification)$`；再一次 `python3 -I tests/attn/test_ratio1_attention_runtime_scalar.py --suite all --exe <debug> --exe <release> --exe <asan> --asan-exe <same asan> --asan-preload <libasan> --artifacts <new directory> --json` 共享上级参照，支持重复 `--case`，未匹配/error/skip/身份漂移非零。ASan 只对精确标记 C++ 子进程预载并设置严格 ASAN/UBSAN 选项，父 Python 不预载；逐调用保存原始流、退出及身份。实际源码变体入口 `python3 -I tests/attn/ratio1_attention_runtime_sensitivity.py --exe <release> --build <release build> --report <new json> --artifacts <new directory>`，支持精确 `--case`；只编译临时 TU，正常完成且目标载荷差异才计检出。原 packed-only 未检出及仅补旧行 packed/scale 的历史证据见 MODEL §4/P0061，不以最终脚本存在重标原窗。只补新增/失败及必要直接回归，不跑旧参照或真实权重。契约见 [RATIO1_ATTENTION_RUNTIME §4](RATIO1_ATTENTION_RUNTIME.md#4-c-接口容量与存储)。 |
| `attn.reindex_attention_runtime.ckpt` | P0062 `tests/tools/test_ckpt_reindex_attention_runtime.py`：同快照 layer.20/24 三十六张量绑定、双 wo_a 转换/独立核验、双方规范空状态连续步进及完整状态/正式共享交接。构建 `df_reindex_attention_runtime_ckpt_exec`，正常与 core sanitizer scope 注册；一次 `python3 -I tests/tools/test_ckpt_reindex_attention_runtime.py --exe <debug> --exe <release> --exe <asan> --asan-exe <same asan> --asan-preload <libasan> --artifacts <new directory> --json` 共享新增合成验证，重复 `--case` 任一未匹配、空集合/error/skip 非零。真实入口 `python3 -I tools/ckpt_reindex_attention_runtime.py --checkpoint <snapshot> --reference <reference root> --exe <debug> --exe <release> --exe <asan> --asan-exe <same asan> --asan-preload <libasan> --steps 5 --stage formal --report <new json> --artifacts <new directory>`；formal 要求进程首次运行、完整形状、已提交干净且稳定的身份窗，不以 worktree 合成代替。两条人工输入逐步交错编码，一次双runtime参照供六模式、两层wo_a各转换/完整核验一次；工具不代做行追加或窗口更新。ASan预载及严格选项仅给标记子进程，父Python不预载；私密环境/报告独占0600，默认执行器及必需fixture身份不能被 `--executor-source` 排除。外层窗口须覆盖慢参照及全部执行器，超时不等于成功；只补新增/失败与必要直接影响项。契约见 [REINDEX_ATTENTION_RUNTIME §5](REINDEX_ATTENTION_RUNTIME.md#5-layer20layer24-绑定与知识路由)，实际覆盖只归 MODEL §4，证据与人工关口归 P0062。 |
| `attn.reindex_attention_runtime.scalar.*` | P0062 公共完整形状消费、状态/联合预检/存储/尾部/资源、完整 MXCSR 代表模式与晚失败/认证保护；构建 `df_reindex_attention_runtime_exec df_reindex_attention_runtime_consumer df_reindex_attention_runtime_contract`，正常与 core sanitizer scope 注册七入口。三配置仅运行 `^attn\.reindex_attention_runtime\.scalar\.(consumer\|contract\|environment\|certification)$`，再一次 `python3 -I tests/attn/test_reindex_attention_runtime_scalar.py --suite all --exe <debug> --exe <release> --exe <asan> --asan-exe <same asan> --asan-preload <libasan> --artifacts <new directory> --json`，同材料上级trace供普通/trace及多执行器共享；`--suite all\|parity\|contract\|harness`、重复 `--case`，任一未匹配/error/skip/身份漂移非零，`--summary` 是输出汇总行的布尔选项，不接路径。ASan仅标记子进程预载并覆盖严格ASAN/UBSAN选项，环境工件0600，逐调用保存原始字节/退出/时间和身份门禁。实际TU变体入口 `python3 -I tests/attn/reindex_attention_runtime_sensitivity.py --exe <release> --build <release build> --report <new json> --artifacts <new directory>`，仅临时编译，正确基线核上级且变体正常完成、定向载荷差异才计检出。原生合同可用 `--suite contract --from-stage <exact stage>` 只续跑指定段及后段，空参/未知或非contract拒绝；历史继承见P，不把定向结果称全套复跑。只补新增/实际影响回归，不跑旧参照或真实权重；契约见 [REINDEX_ATTENTION_RUNTIME §4](REINDEX_ATTENTION_RUNTIME.md#4-c-接口存储与提交)，覆盖只归 MODEL §4，证据/人工关口归 P0062。 |
| `attn.ratio1_reuse_attention_runtime.ckpt` | P0063 只构建 `df_ratio1_reuse_attention_runtime_ckpt_exec`，正常与 core sanitizer scope 精确注册本入口；通用 flags 检查器未列新目标，须专项核实际编译命令、生产库 strict FP 与 sanitizer 配置。集中合成命令 `python3 -I tests/tools/test_ckpt_ratio1_reuse_attention_runtime.py --exe <debug> --exe <release> --exe <asan> --asan-exe <same asan> --asan-preload <libasan> --artifacts <new directory> --json`；支持重复 `--case`，无 `--suite`，任一未匹配/空集/error/skip 非零，summary 的 `success` 为布尔值。真实入口 `python3 -I tools/ckpt_ratio1_reuse_attention_runtime.py --checkpoint <snapshot> --reference <reference root> --exe <debug> --exe <release> --exe <asan> --asan-exe <same asan> --asan-preload <libasan> --steps 5 --stage formal --report <new json> --artifacts <new directory>`；CLI steps 接受1..63，本项正式验收至少五步，formal 限进程首次 run、完整模型形状、已提交干净检出及稳定身份窗，不以 worktree 合成代替。三层 wo_a 各转换/完整独立核验一次，一份新三 runtime 编排参照供普通执行器共享，无 runtime trace；工具不代做行追加、窗口或位置更新。严格 ASAN/UBSAN 选项与预载只给精确标记 C++ 子进程，父 Python 不预载；环境/raw/报告独占0600，工件目录0700。`--executor-source` 只能追加身份依赖，默认执行器与必需 fixture 不可排除；外层窗口覆盖慢参照及全部执行器，只补失败/新增与实际影响项。契约见 [RATIO1_REUSE_ATTENTION_RUNTIME §5](RATIO1_REUSE_ATTENTION_RUNTIME.md#5-三层真实绑定与知识路由)，覆盖只归 MODEL §4，原始失败、成本与人工关口归 P0063。[代码] |
| `attn.ratio1_reuse_attention_runtime.scalar.*` | P0063 构建 `df_ratio1_reuse_attention_runtime_{exec,consumer,contract}`，正常与 core sanitizer scope 注册七入口。三配置只执行 consumer/contract/environment/certification；再集中一次 `python3 -I tests/attn/test_ratio1_reuse_attention_runtime_scalar.py --exe <debug> --exe <release> --exe <asan> --asan-exe <same asan> --asan-preload <libasan> --suite all --json --artifacts <new directory>` 共享上级参照。支持 `all\|parity\|contract\|harness`、重复 `--case`；空集/未匹配/error/skip/身份漂移非零，summary 为 marker 计数行后接 JSON，`success` 是通过方法数。原生 ASan 仅给 C++ 子进程严格 ASAN/UBSAN 选项与预载，父 Python 不预载；raw/环境0600。合同 `--suite contract --from-stage <exact stage>` 可续跑指定段及后段，非法组合/空参拒绝。实际源码变体用 `python3 -I tests/attn/ratio1_reuse_attention_runtime_sensitivity.py --exe <release> --build <release build> --report <new json> --artifacts <new directory>`，正常完成且正式载荷差异才计检出。只补新增/失败和旧 Reuse 直接消费/合同，不重跑已审独立参照；契约见 [RATIO1_REUSE_ATTENTION_RUNTIME §4](RATIO1_REUSE_ATTENTION_RUNTIME.md#4-c-接口与本层提交)，覆盖归 MODEL §4，证据/人工关口归 P0063。[代码] |
| `attn.ratio1_attention_sublayer.ckpt` | P0064 仅增编 `df_ratio1_attention_sublayer_ckpt_exec`，正常/core sanitizer scope 注册；生产库 strict FP 与新目标 sanitizer 标志须专项核实际命令。集中合成入口 `python3 -I tests/tools/test_ckpt_ratio1_attention_sublayer.py --exe <debug> --exe <release> --exe <asan> --asan-exe <same asan> --asan-preload <libasan> --artifacts <new directory> --json`；支持重复 `--case` 取并集，空/重复/未匹配模式、error/skip/身份漂移非零，唯一 `P0064_CKPT_RATIO1_ATTENTION_SUBLAYER_CASES_SUMMARY <json>` 的 success 为布尔。真实入口 `python3 -I tools/ckpt_ratio1_attention_sublayer.py --checkpoint <snapshot> --reference <reference root> --exe <debug> --exe <release> --exe <asan> --asan-exe <same asan> --asan-preload <libasan> --steps 5 --stage worktree --report <new json> --artifacts <new directory>`；非私有形状至少五步，formal 另须首次 run、完整模型形状及已提交干净稳定身份窗，worktree 不替代。一次新组合参照与一次 wo_a 转换/完整核验供三配置普通/观测共享；工具不代做状态更新。父 Python 禁止 preload，plain/转换不继承 sanitizer 变量，仅标记子进程强制严格 ASAN/UBSAN；启动辅助短时修改父环境，仅供串行使用。报告/raw 独占0600、目录0700；必需报告含原始流 hex，artifacts 为额外分文件，临时转换载荷运行后删除。`--executor-source` 不排除默认执行器/必需依赖；只补失败/新增及实际受影响项，原失败保留。契约见 [RATIO1_ATTENTION_SUBLAYER §5](RATIO1_ATTENTION_SUBLAYER.md#5-layer20-绑定与知识路由)，覆盖归 MODEL §4，证据/人工关口归 P0064。[代码] |
| `attn.ratio1_attention_sublayer.scalar.*` | P0064 构建 `df_ratio1_attention_sublayer_{exec,consumer,contract}`，正常/core sanitizer scope 注册七入口；通用 flags 检查器未列新目标，须专项核实际编译命令及 attention strict FP/sanitizer 标志。三配置只执行 consumer/contract/environment/certification，再集中一次 `python3 -I tests/attn/test_ratio1_attention_sublayer_scalar.py --suite all --json --exe <debug> --exe <release> --exe <asan> --asan-exe <same asan> --asan-preload <libasan> --artifacts <new directory>`，同请求一次上级 trace 共享普通/观测与多执行器。支持 `all\|parity\|contract\|harness`、重复 `--case`，空集/未匹配/error/skip/身份漂移非零；唯一 `P0064_RATIO1_ATTENTION_SUBLAYER_SCALAR_CASES_SUMMARY <json>` 行，success 为布尔。仅标记 C++ 子进程预载并覆盖严格 ASAN/UBSAN 选项，父 Python 不预载；逐调用原始流/时间/环境子集和源码/执行器身份0600，外层完整环境另留。生产 TU 变体入口 `python3 -I tests/attn/ratio1_attention_sublayer_sensitivity.py --exe <release> --build <release build> --report <new json> --artifacts <new directory>`，`--case` 定向选择；仅临时编译，同材料正确基线核上级，变体正常完成并改变正式指定载荷才计检出。直接回归仅受影响 Full runtime consumer/contract，不重跑旧参照/旧全量；本阶段不读 checkpoint，干净与真实验证另经人工关口。契约见 [RATIO1_ATTENTION_SUBLAYER §4](RATIO1_ATTENTION_SUBLAYER.md#4-c-接口与整体交付)，覆盖归 MODEL §4，证据归 P0064。[代码] |
| `attn.ratio1_attention_sublayer` | P0064 `tests/attn/test_ratio1_attention_sublayer.py`：ratio-1 Full 残差半层组合参照与新增接缝/预检/失败验证，契约见 [RATIO1_ATTENTION_SUBLAYER §1～§3](RATIO1_ATTENTION_SUBLAYER.md)，覆盖只归 MODEL §4。运行 `python3 -I <repo>/tests/attn/test_ratio1_attention_sublayer.py --suite all --json --summary <new path>`；支持 `all\|combination\|contract\|sensitivity`、重复 `--case`（逐个须命中、取并集），未知/空集/error/skip 非零，summary 独占创建且 success 为布尔值。仅正常 Debug/Release 注册同一脚本及 `PYTHONDONTWRITEBYTECODE=1`，两个 sanitizer scope 不注册；配置/列举不构建或运行旧测试。只执行新增/失败及实际受影响项；参照阶段不读真实权重，正式生产/绑定另经人工关口。[代码] |
| `attn.ratio1_reuse_attention_runtime` | P0063 `tests/attn/test_ratio1_reuse_attention_runtime.py`：Reuse 跨步编排参照与独立增量验证；契约见 [RATIO1_REUSE_ATTENTION_RUNTIME §1～§3](RATIO1_REUSE_ATTENTION_RUNTIME.md)，覆盖只归 MODEL §4。运行 `python3 -I <repo>/tests/attn/test_ratio1_reuse_attention_runtime.py --suite all --json --summary <new path>`；支持 `all\|combination\|contract\|sensitivity` 与重复 `--case`（逐个须命中、取并集），空集/error/skip 非零，summary 独占创建。仅正常 Debug/Release 注册同一脚本及 `PYTHONDONTWRITEBYTECODE=1`，sanitizer scope 不注册；配置/列举不执行项目目标或旧测试，新增数值集中一次，修补只补新增/失败及实际影响项。证据与参照人工关口归 P0063。[代码] |
| `attn.reindex_attention_runtime` | P0062 `tests/attn/test_reindex_attention_runtime.py`：Reindex 跨步编排参照、独立组件期望及新增状态/借用/提交验证；契约见 [REINDEX_ATTENTION_RUNTIME §1～§3](REINDEX_ATTENTION_RUNTIME.md)，实际覆盖只归 MODEL §4。直接运行 `python3 -I <repo>/tests/attn/test_reindex_attention_runtime.py --suite all --json --summary <new path>`，支持 `--suite all\|combination\|contract\|sensitivity` 与重复 `--case`（任一未匹配非零）；error/skip/空集合非零，报告独占。仅正常 Debug/Release 注册同一脚本及 `PYTHONDONTWRITEBYTECODE=1`，两个 sanitizer scope 不注册；配置核对不构建或执行旧测试。继承已过证据，修补只跑失败/新增及实际影响项，不读权重；跨窗有效方法核源码/助手 AST 与原始结果，不称最终源码全套单窗通过。证据及参照人工关口归 P0062。 |
| `attn.ratio1_attention_runtime` | P0061 `tests/attn/test_ratio1_attention_runtime.py`：ratio-1 Full 跨步编排参照、独立期望及新增状态/发布/失败接缝验证；契约见 [RATIO1_ATTENTION_RUNTIME §1～§3](RATIO1_ATTENTION_RUNTIME.md)，实际覆盖只归 MODEL §4。直接运行 `python3 -I <repo>/tests/attn/test_ratio1_attention_runtime.py --suite all --json --summary <new path>`，支持 `--suite all\|combination\|contract\|environment` 和重复 `--case`（任一未匹配非零）；error/skip/空集合非零，报告独占。仅正常 Debug/Release 注册同一 Python 命令及 `PYTHONDONTWRITEBYTECODE=1`，两个 sanitizer scope 不注册；配置核对不构建 C++。继承已过证据，修补只执行失败/新增及实际受影响项，不复跑旧套件或读取权重；跨窗有效方法须核源码/助手身份和原始结果，不能称最终源码全套单窗通过。证据及人工关口归 P0061。 |
| `attn.ratio1_reuse_attention` | P0060 `tests/attn/test_ratio1_reuse_attention.py`：ratio-1 Reuse 独立参照、独立期望、正式选择适配及新增接缝验证；契约见 [RATIO1_REUSE_ATTENTION §1～§3](RATIO1_REUSE_ATTENTION.md)，实际覆盖只归 MODEL §4。直接运行 `python3 -I <repo>/tests/attn/test_ratio1_reuse_attention.py -v`，定向补证可在 `-v` 前列出 `Class.test_method`；仅正常 Debug/Release 注册同一 Python 命令和 `PYTHONDONTWRITEBYTECODE=1`，两个 sanitizer scope 不注册。原生 unittest 的零命中/skip 不使退出码失败，验收须另核目标方法非空、完整执行且无 skip，不能只看退出码。继承已过证据，仅新增或失败/受影响项定向验证，不构建项目 C++ target、不读权重或重跑旧套件；证据及人工关口归 P0060。 |
| `attn.ratio1_reuse_attention.scalar.*` | P0060 公共完整模型零参数 smoke、正式选择借用、联合预检/存储/尾部、selected 读域、MXCSR 与真实晚失败/认证耗尽；构建 `df_ratio1_reuse_attention_exec df_ratio1_reuse_attention_consumer df_ratio1_reuse_attention_contract`，正常与 core sanitizer scope 注册七入口。三配置只运行 `^attn\.ratio1_reuse_attention\.scalar\.(consumer\|contract\|environment\|certification)$`，再一次 `python3 -I tests/attn/test_ratio1_reuse_attention_scalar.py --suite all --exe <debug> --exe <release> --exe <asan> --asan-exe <same asan> --asan-preload <libasan> --artifacts <new directory> --json` 共享上级参照；支持 `--suite all\|parity\|contract\|harness`、重复 `--case`，任一未匹配/error/skip 非零，保存逐调用原始字节、时间/环境及源码/二进制起止身份。ASan 仅作用精确标记 C++ 子进程，直接原生 ASan 用定向 `LD_PRELOAD=<libasan>` 和既有严格 ASAN/UBSAN 选项，父 Python 不预载。实际源码变体入口 `python3 -I tests/attn/ratio1_reuse_attention_sensitivity.py --exe <Release exe> --build <Release build> --report <new json> --artifacts <new directory>`，仅编译临时生产 TU；`--case` 精确选择，正确基线及变体均须正常完成且定向字段差异才计检出。只补新增/实际受影响路径，旧参照及旧长证明不重跑；契约见 [RATIO1_REUSE_ATTENTION §4](RATIO1_REUSE_ATTENTION.md#4-c-接口工作区与统一交付)，覆盖只归 MODEL §4，证据与人工关口归 P0060。 |
| `attn.ratio1_reuse_attention.ckpt` | P0060 `tests/tools/test_ckpt_ratio1_reuse_attention.py`：三层独立合成绑定/转换期望、正式共享交接、身份/协议/故障门禁；构建 `df_ratio1_reuse_attention_ckpt_exec`，正常与 core sanitizer scope 注册。集中运行 `python3 -I tests/tools/test_ckpt_ratio1_reuse_attention.py --exe <debug> --exe <release> --exe <asan> --asan-exe <same asan> --asan-preload <libasan> --artifacts <new directory> --json`，一份期望共享各模式；重复 `--case` 取匹配方法并集且每个模式串均须命中，空集合/error/skip 非零。离线真实入口 `python3 -I tools/ckpt_ratio1_reuse_attention.py --checkpoint <snapshot> --reference <reference root> --exe <debug> --exe <release> --exe <asan> --asan-exe <same asan> --asan-preload <libasan> --steps 5 --stage worktree --report <new json> --artifacts <new directory>`；ASan 仅预载精确标记子进程，三份 wo_a 各转换一次并独立核验。报告/工件路径独占且在 checkpoint 外，环境记录私密保存；`--executor-source` 仅追加依赖，不能删默认闭包。外层超时不等同数值失败或成功，不覆盖原始工件、补造报告或重跑已过链；本次超时与单模式恢复身份限制只归 MODEL §4/P0060。`--stage formal` 另须完整形状及已提交干净身份窗；外层时限须覆盖完整慢参照和六模式，避免提前终止父进程。合成与真实各用一份新组合参照，不逐配置重复求值。契约见 [RATIO1_REUSE_ATTENTION §5](RATIO1_REUSE_ATTENTION.md#5-layer20layer24layer25-真实绑定与知识路由)。 |
| `attn.reindex_attention` | P0059 `tests/attn/test_reindex_attention.py`：Reindex 主注意力独立参照、期望与新增验证；契约见 [REINDEX_ATTENTION §1～§3](REINDEX_ATTENTION.md)，实际覆盖只归 MODEL §4。支持任意 cwd、`--suite all\|combination\|contract\|environment\|harness`、重复 `--case`（任一未匹配非零）、`--json` 与 `--summary <new path>` 独占报告；error/skip/空集合非零。正常 Debug/Release 注册同一 Python 命令与 `PYTHONDONTWRITEBYTECODE=1`，两个 sanitizer scope 不注册；直接运行 `python3 -I <repo>/tests/attn/test_reindex_attention.py --json --summary <new path>`。配置/注册只读核对后一次新增套件，修补仅执行失败/新增及实际受影响项，不复跑旧套件、构建 C++ 或读取权重；证据与人工关口归 P0059。 |
| `attn.reindex_attention.scalar.*` | P0059 公共头消费、联合预检/存储/尾部、池内预检与有界读域、完整 MXCSR 代表模式、晚失败统一交付及私有认证预算验证；构建 `df_reindex_attention_exec df_reindex_attention_consumer df_reindex_attention_contract`，正常与既有 core sanitizer scope 注册七入口。三配置仅运行 `^attn\.reindex_attention\.scalar\.(consumer\|contract\|environment\|certification)$`，再集中运行 `python3 -I tests/attn/test_reindex_attention_scalar.py --suite all --exe <debug> --exe <release> --exe <asan> --asan-exe <same asan> --asan-preload <libasan> --artifacts <new directory> --json`，同材料只求一份上级参照供普通/trace 及多执行器复用。支持重复 `--case`，任一未匹配/error/skip/身份漂移非零；ASan 仅预载精确标记的 C++ 子进程，父 Python 不预载。真实源码变体入口 `python3 -I tests/attn/reindex_attention_sensitivity.py --exe <Release exe> --build <Release build> --report <new json> --artifacts <new directory>` 只编译临时生产 TU，正确基线与变体均须正常完成并在定向字段产生数值差异；拒绝/故障不计检出。仅补实际受影响的直接回归，不重跑旧全量、已审参照或真实证明；公共完整形状的原生 smoke 与默认私有数值覆盖分开，wire 容量不代表完整权重数值已测。契约见 [REINDEX_ATTENTION §4](REINDEX_ATTENTION.md#4-c-接口工作区与统一交付)，覆盖只归 MODEL §4，证据及人工关口归 P0059。 |
| `attn.reindex_attention.ckpt` | P0059 `tests/tools/test_ckpt_reindex_attention.py`：独立双层合成绑定/转换期望、正式双路行→源池→消费主注意力及双局部历史、共享参照、身份/协议/故障负控；构建 `df_reindex_attention_ckpt_exec`，正常与 core sanitizer scope 注册。集中运行 `python3 -I tests/tools/test_ckpt_reindex_attention.py --exe <debug> --exe <release> --exe <asan> --asan-exe <same asan> --asan-preload <libasan> --artifacts <new directory> --json`；支持重复 `--case`，任一未匹配/error/skip 非零，失败仅定向补证，不重跑旧证明。ASan仅精确标记C++子进程，父Python不预载，单执行器辅助按实际选择过滤默认环境。离线真实入口 `python3 -I tools/ckpt_reindex_attention.py --checkpoint <snapshot> --exe <exe> [--exe <exe> ...] --steps 5 --stage worktree --report <new json> --artifacts <new directory>`，配 `--asan-exe` / `--asan-preload` 仅作用标记子进程。两层wo_a各由首执行器转换一次并独立全载荷核验，一份新组合参照供全部模式共享；报告和工件路径独占且不能位于checkpoint内。`--stage formal` 另须完整形状、已提交干净身份窗及进程首次调用，不以worktree替代。契约见 [REINDEX_ATTENTION §5](REINDEX_ATTENTION.md#5-layer20layer24-真实绑定与知识路由)，实际覆盖只归 MODEL §4，证据及人工关口归 P0059。 |
| `attn.ratio1_attention` | P0058 `tests/attn/test_ratio1_attention.py`：ratio-1 Full 主注意力参照、独立接缝期望与新增验证；契约见 [RATIO1_ATTENTION §1～§3](RATIO1_ATTENTION.md)，覆盖只归 MODEL §4。支持任意 cwd、`--suite all\|combination\|contract\|environment\|harness`、重复 `--case`（任一未匹配非零）、`--json` 与 `--summary <new path>` 独占报告；error/skip/空集合非零。正常 Debug/Release 注册相同 Python 命令，两个 sanitizer scope 不注册；直接运行 `python3 -I <repo>/tests/attn/test_ratio1_attention.py --json --summary <new path>`，配置/注册核对后一次新增验证，修复仅定向补证，不构建 C++、读取权重或重跑旧套件。证据与人工关口归 P0058。 |
| `attn.ratio1_attention.scalar.*` | P0058 公共头消费、联合预检/存储/资源、晚失败保护、完整 MXCSR 代表模式与私有预算验证；构建 `df_ratio1_attention_exec df_ratio1_attention_consumer df_ratio1_attention_contract`，正常与 core sanitizer scope 注册七入口。三配置仅运行 `^attn\.ratio1_attention\.scalar\.(consumer\|contract\|environment\|certification)$`，再一次 `tests/attn/test_ratio1_attention_scalar.py --suite all --exe <debug> --exe <release> --exe <asan> --asan-exe <asan> --asan-preload <libasan> --artifacts <new directory> --json` 共享上级参照；支持重复 `--case`，任一未匹配/error/skip 非零。ASan 只预载标记的 C++ 子进程；若宿主预装库先于 libasan，原生执行器也仅对子进程设置 `LD_PRELOAD=<libasan>`，不预载父 Python。真实源码变体入口 `tests/attn/ratio1_attention_sensitivity.py --exe <Release exe> --build <Release build> --report <new json> --artifacts <new directory>` 只编译临时生产 TU，正确基线与变体均须正常完成，定向字段差异才算检出。仅补实际影响的直接回归，旧参照及 checkpoint 证明不重跑；契约见 [RATIO1_ATTENTION §4](RATIO1_ATTENTION.md#4-c-接口工作区与统一交付)，覆盖只归 MODEL §4。 |
| `attn.ratio1_attention.ckpt` | P0058 `tests/tools/test_ckpt_ratio1_attention.py`：独立合成绑定、wo_a 转换核验、正式双路行→主注意力→current KV 窗口续接、单参照多执行器复用及身份/协议/故障负控；构建 `df_ratio1_attention_ckpt_exec`，正常与 core sanitizer scope 注册。集中运行 `python3 -I tests/tools/test_ckpt_ratio1_attention.py --exe <debug> --exe <release> --exe <asan> --asan-exe <same asan> --asan-preload <libasan> --artifacts <new directory> --json`，支持重复 `--case`，任一未匹配/error/skip 非零；失败仅定向补证，不重跑旧证明。ASan 只预载标记 C++ 子进程，父 Python 不预载。离线真实入口 `python3 -I tools/ckpt_ratio1_attention.py --checkpoint <snapshot> --exe <exe> [--exe <exe> ...] --steps 5 --stage worktree --report <new json> --artifacts <new directory>`；工具以 `--asan-exe` 标记子进程并配同一 preload。`--stage formal` 另须完整模型形状、干净身份窗及进程首次调用，不以 worktree 报告替代。契约见 [RATIO1_ATTENTION §5](RATIO1_ATTENTION.md#5-layer20-真实绑定与知识路由)，实际覆盖只归 MODEL §4，证据及人工关口归 P0058。 |
| `attn.compressor` | `tests/attn/test_compressor.py`：ratio-2 单 token 压缩参照、独立期望、跨步状态/池化舍入、完成错误求值检出、预检/快照与 Python 环境；契约见 [COMPRESSOR §1～§3](COMPRESSOR.md)。可从任意目录运行，支持 `--suite all\|combination\|contract\|environment`、重复 `--case`，error/skip/真实无匹配非零。仅正常 Debug/Release 注册，同一 Python 命令复用一次新增套件，不进入 sanitizer scope；无 C++ build、权重或网络依赖。证据与审议归 P0049，覆盖归 MODEL §4。 |
| `attn.compressed_attention.ckpt` | `tests/tools/test_ckpt_compressed_attention.py`：layer.2 二十一张量合成绑定、独立原始字节/wo_a 转换、正式状态/latent/双路行及当前 KV 窗口续接、普通/trace/多执行器共享参照与身份/协议故障负控；正常与 core sanitizer scope 注册。支持重复 `--exe`/`--case`，`--asan-exe` 配 `--asan-preload` 仅预载指定 C++ 子进程；无匹配/部分无匹配/error/skip 非零。绑定/拒绝主要首执行器，共享参照用例另覆盖全部执行器；合成不读取真实权重。契约见 [COMPRESSED_ATTENTION §5](COMPRESSED_ATTENTION.md#5-layer2-真实绑定与知识路由)，覆盖归 MODEL §4；三配置构建/编译选项与注册 argv/environment 核对后，一次驱动共享新增套件，不重复已审组件证明。 |
| `attn.compressed_attention.scalar.*` | P0052 完整模型非空公共消费、合同/资源/完整 MXCSR，以及 `test_compressed_attention_scalar.py` 的上级参照对照与协议故障负控；正常与 core sanitizer scope 注册六入口。驱动支持 `--suite all\|parity\|contract\|harness`、重复 `--exe`/`--case`（无匹配或部分无匹配非零），ASan 子进程定向设置见本节；成功数值 case 的上级拒绝不能降为通过，error/skip 非零。契约见 [COMPRESSED_ATTENTION §4](COMPRESSED_ATTENTION.md#4-c-接口容量与整体交付)，覆盖归 MODEL §4，生产证据及人工关口归 P0052。 |
| `attn.compressed_attention_runtime.ckpt` | `tests/tools/test_ckpt_compressed_attention_runtime.py`：独立合成 checkpoint 绑定与 wo_a 核验、五步完整状态续接及最小 trace、共享参照、多执行器、source-only helper 和模块/源码/载荷/输入工件/执行器身份门禁、协议/容差/报告目标负控。正常与 core sanitizer scope 注册；支持重复 `--exe`/`--case`，`--asan-exe` 配 `--asan-preload` 仅作用于指定 C++ 子进程，`--artifacts <new directory>` 保留驱动子进程原始请求及退出/stdout/stderr。任一过滤无匹配/error/skip 非零；不读取真实权重。契约见 COMPRESSED_ATTENTION_RUNTIME §5，覆盖只归 MODEL §4。 |
| `attn.compressed_attention_runtime.scalar.*` | P0053 完整模型两步公共消费、C++ 事务/容量/存储/资源/完整 MXCSR，以及 `test_compressed_attention_runtime_scalar.py` 的上级参照对照和协议故障负控；正常与 core sanitizer scope 注册六入口。驱动支持 `--suite all\|parity\|contract\|harness`、重复 `--exe`/`--case`，任一过滤无匹配/error/skip 非零；成功域的上级拒绝不能降为通过。契约见 [COMPRESSED_ATTENTION_RUNTIME §4](COMPRESSED_ATTENTION_RUNTIME.md#4-c-接口容量与存储)，覆盖归 MODEL §4，生产证据及人工关口归 P0053。 |
| `attn.reuse_compressed_attention.scalar.*` | P0054 公共完整形状 zero/shared 两步消费、C++ 合同/资源/完整 MXCSR，以及 `test_reuse_compressed_attention_scalar.py` 的已审上级对照、Full 发布→Reuse 连续交接及协议故障负控；正常与 core sanitizer scope 注册六入口。支持 `--suite all\|parity\|contract\|harness`、重复 `--exe`/`--case`（所选域内任一过滤无匹配/error/skip 非零）、`--json`、`--artifacts <new directory>` 保存逐 invocation 完整原始请求/退出/stdout/stderr 与摘要。ASan 用 `--asan-exe <exact exe>` 配 `--asan-preload <library>` 只预载指定 C++ 子进程，父 Python 不预载。源码变体入口 `tests/attn/reuse_compressed_attention_sensitivity.py --exe <Release exe> --build <Release build> --report <new json> [--case <mutation>] [--artifacts <new directory>]` 只编译临时副本，保存成功基线与变体的编译/执行证据；仅定向正式字段完成错误求值的差异算检出。契约见 REUSE_COMPRESSED_ATTENTION §4 与 COMPRESSED_ATTENTION_RUNTIME §6，覆盖只归 MODEL §4，证据与生产人工关口归 P0054。 |
| `attn.reuse_compressed_attention` | `tests/attn/test_reuse_compressed_attention.py`：P0054 Reuse 独立编排与共享消费期望、Full 正式发布/连续状态交接、有效错误求值、联合快照/失败传播和 Python 环境；契约见 [REUSE_COMPRESSED_ATTENTION](REUSE_COMPRESSED_ATTENTION.md)、[COMPRESSED_ATTENTION_RUNTIME §6](COMPRESSED_ATTENTION_RUNTIME.md#6-full-正式选择发布)，实际覆盖只归 MODEL §4。支持任意 cwd、`--suite all\|combination\|contract\|environment`、重复 `--case`（子串并集）及 `--json`，无匹配/error/skip 非零。仅正常 Debug/Release 注册同一 Python 入口，sanitizer scope 不注册；直接运行 `PYTHONDONTWRITEBYTECODE=1 python3 <repo>/tests/attn/test_reuse_compressed_attention.py`。配置/注册核对后一次新增套件，修复只定向补证，不构建 C++、读取真实权重或重跑旧验收；证据、成本及参照人工关口归 P0054。 |
| `attn.compressed_attention_runtime` | `tests/attn/test_compressed_attention_runtime.py`：P0053 独立跨步编排参照、状态/窗口/可见性及 top-k 接缝期望、测试侧错误历史、联合快照/失败传播与 Python 环境；契约见 [COMPRESSED_ATTENTION_RUNTIME §1～§3](COMPRESSED_ATTENTION_RUNTIME.md)，覆盖归 MODEL §4。支持任意 cwd、`--suite all\|combination\|contract\|environment`、重复 `--case`（子串并集）及 `--json`；无匹配/error/skip 非零。仅正常 Debug/Release 注册同一 Python 入口，sanitizer scope 不注册；直接运行 `PYTHONDONTWRITEBYTECODE=1 python3 <repo>/tests/attn/test_compressed_attention_runtime.py`，只收集新增用例，不构建 C++、读取真实权重或重跑旧验收。配置登记核对后复用一次套件，修复只补受影响项；证据、成本及参照人工关口归 P0053。 |
| `attn.compressed_attention` | `tests/attn/test_compressed_attention.py`：显式双路历史上的单 token Full 压缩注意力组合参照、独立接缝期望、真实选槽消费及完成错误求值、联合快照/失败传播与 Python 环境；契约见 [COMPRESSED_ATTENTION §1～§3](COMPRESSED_ATTENTION.md)，覆盖归 MODEL §4。支持任意 cwd、`--suite all\|combination\|contract\|environment`、重复 `--case`（子串并集）；无匹配/error/skip 非零。仅正常 Debug/Release 注册同一 Python 命令，sanitizer scope 不注册；直接运行 `PYTHONDONTWRITEBYTECODE=1 python3 <repo>/tests/attn/test_compressed_attention.py`，不构建 C++、读取真实权重或重跑旧验收。证据、增量成本及参照人工关口归 P0052。 |
| `attn.ratio1_index_k` / `attn.candidate_indexer` | `tests/attn/test_ratio1_index_k.py`、`tests/attn/test_candidate_indexer.py`：P0055 索引行生产、Full 检索与候选池参照新增验证；契约见 [CANDIDATE_INDEXER §1～§3](CANDIDATE_INDEXER.md)，实际覆盖只归 MODEL §4。支持任意 cwd、`--suite all\|combination\|contract\|environment`、重复 `--case`（子串并集，任一未匹配非零）及 `--json` 逐方法状态/耗时与汇总；error/skip/空集合非零。仅正常 Debug/Release 注册相同 Python 入口，sanitizer scope 不注册；直接运行 `PYTHONDONTWRITEBYTECODE=1 python3 <repo>/tests/attn/test_ratio1_index_k.py --json` 与对应 candidate 脚本，配置/注册核对后各一次新增套件，修复仅定向补证。无 C++ build、真实权重或网络依赖，不重跑旧验收；证据、成本与参照人工关口归 P0055。 |
| `attn.candidate_indexer.scalar.*` | P0055 的 ratio-1 行生产/Full 检索公共消费、C++ 合同/资源/完整 MXCSR，以及 `tests/attn/test_candidate_indexer_scalar.py` 上级对照与协议负控；构建 `df_candidate_indexer_exec df_candidate_indexer_consumer df_candidate_indexer_contract`，正常与既有 core sanitizer scope 注册六入口。驱动支持 `--suite all\|parity\|contract\|harness`、重复 `--exe`/`--case`、`--json` 和 `--artifacts <new directory>`，保留逐 invocation 原始请求/响应/退出与身份；任一未匹配/error/skip 非零。ASan 用 `--asan-exe <已列入 --exe 的路径>` 配 `--asan-preload <library>`，仅作用于指定 C++ 子进程。契约见 [CANDIDATE_INDEXER §4](CANDIDATE_INDEXER.md#4-c-接口与交付)，覆盖只归 MODEL §4，证据与人工关口归 P0055。 |
| `attn.reindex_indexer.ckpt` | P0056 `tests/tools/test_ckpt_reindex_indexer.py`：layer.20→layer.24 十六张量独立字节绑定、消费层编码/短读拒绝、双方实际 qr、正式历史/候选池直接交接、普通/trace 及身份/协议/执行器故障负控；构建 `df_reindex_indexer_ckpt_exec`，正常与既有 core sanitizer scope 注册。共享成功链覆盖全部执行器，绑定/故障主要首执行器；合成不读真实权重，入口参数及实际覆盖见本节与 MODEL §4，契约见 REINDEX_INDEXER §5。 |
| `attn.candidate_indexer.ckpt` | P0055 的 `tests/tools/test_ckpt_candidate_indexer.py`：layer.20 十张量独立合成绑定、正式行/qr/完整历史及 selected/pool 连续贯通、源码/载荷/执行器身份和协议故障负控；构建 `df_candidate_indexer_ckpt_exec`，正常与既有 core sanitizer scope 注册。支持重复 `--exe`/`--case`、`--json`、`--artifacts <new directory>`；任一无匹配/error/skip 非零。`--asan-exe` 标记已列入 `--exe` 的精确路径，配 `--asan-preload` 仅预载指定 C++ 子进程，父 Python 不预载。共享成功链覆盖全部执行器，绑定/故障主要首执行器；不读真实权重。契约见 [CANDIDATE_INDEXER §5](CANDIDATE_INDEXER.md#5-layer20-真实绑定与知识路由)，覆盖归 MODEL §4。 |
| `attn.full_indexer` | `tests/attn/test_full_indexer.py`：显式完整历史上的单 query Full 检索参照、独立接缝期望、截断/同分/错误求值、预检/快照与 Python 环境；契约见 [INDEXER §1～§3](INDEXER.md)。支持任意 cwd、`--suite all\|combination\|contract\|environment`、重复 `--case`；error/skip/无匹配及部分无匹配非零。仅正常 Debug/Release 注册同一 Python 命令，两个 sanitizer scope 不注册；新增验证按有效窗口复用，只补实际修改影响的直接项，无 C++ build、权重或网络依赖。证据及人工审议归 P0051，覆盖归 MODEL §4。 |
| `attn.full_indexer.ckpt` | `tests/tools/test_ckpt_full_indexer.py` 的 layer.2 十一张量合成绑定、独立字节/精确拓宽、实际状态/latent/索引历史与末步 qr/检索贯通、身份与协议故障负控；构建 `df_full_indexer_ckpt_exec`，正常与既有 core sanitizer scope 注册。支持重复 `--exe`/`--case`，`--asan-exe` 配 `--asan-preload` 只预载已列出的 C++ 子进程；无匹配/部分无匹配/error/skip 非零。直接绑定/拒绝主要用首执行器，多执行器报告另覆盖三配置；合成不读取真实权重，契约见 [INDEXER §5](INDEXER.md#5-layer2-真实绑定与知识路由)，覆盖归 MODEL §4。 |
| `attn.full_indexer.scalar.*` | 完整模型非空公共消费、C++ 合同/资源/环境及 `test_full_indexer_scalar.py` 的上级参照对照和协议负控；正常与既有 core sanitizer scope 注册六入口。驱动支持 `--suite all\|parity\|contract\|harness`、重复 `--exe`/`--case`，无匹配/部分无匹配/error/skip 非零；只验证新增生产边界，不执行旧参照套件。契约见 [INDEXER §4](INDEXER.md#4-c-接口与存储)，覆盖归 MODEL §4，生产证据及人工关口归 P0051。 |
| `attn.compressed_kv` | `tests/attn/test_compressed_kv.py`：双路组合参照、独立接缝/重建期望、完成错误求值、预检/快照、失败交付与 Python 环境；契约见 [COMPRESSED_KV §1～§3](COMPRESSED_KV.md)。支持任意 cwd、`--suite all\|combination\|contract\|environment`、重复 `--case`；error/skip/无匹配及部分无匹配非零。仅正常 Debug/Release 注册同一 Python 命令并复用一次新增套件，两个 sanitizer scope 不注册；无需 C++ build、权重或网络。证据及审议归 P0050，覆盖归 MODEL §4。 |
| `attn.compressed_kv.scalar.*` | P0050 公共完整形状消费、合同/环境及 `test_compressed_kv_scalar.py` 的上级参照对照/执行器协议负控；构建 `df_compressed_kv_{exec,consumer,contract}`，正常及既有 core sanitizer scope 注册六入口。驱动支持 `--suite all\|parity\|contract\|harness`、重复 `--exe`/`--case`，无匹配/部分无匹配/error/skip 非零；不重跑已审独立参照。契约见 [COMPRESSED_KV §4](COMPRESSED_KV.md#4-c-接口与整体提交)，覆盖归 MODEL §4。 |
| `attn.compressed_kv.ckpt` | `tests/tools/test_ckpt_compressed_kv.py`：layer.2 五张量合成绑定、独立字节/精确拓宽、实际返回状态与 latent 双路贯通、身份及故障负控；构建 `df_compressed_kv_ckpt_exec`，正常及既有 core sanitizer scope 注册。支持重复 `--exe`/`--case`，以 `--asan-exe` 标记已列出的执行器并配 `--asan-preload`，不重复追加；无匹配/部分无匹配/error/skip 非零。合成不读取真实权重，契约见 COMPRESSED_KV §5。 |
| `attn.compressor.scalar.*` | P0049 公共完整形状两步消费、合同/环境、`test_compressor_scalar.py` 上级参照对照及协议负控；构建 `df_compressor_{exec,consumer,contract}`，正常及既有 core sanitizer scope 注册。仅选择 `^attn\.compressor\.scalar\.`，不重跑已审参照；契约见 [COMPRESSOR §4](COMPRESSOR.md#4-c-接口与整体提交)，覆盖归 MODEL §4。 |
| `attn.compressor.ckpt` | `tests/tools/test_ckpt_compressor.py` 的 layer.2 三张量合成绑定、BF16 精确拓宽、实际跨步状态、普通/trace 与身份/故障负控；构建 `df_compressor_ckpt_exec`，正常及既有 core sanitizer scope 注册。支持重复 `--exe`、`--case` 及上述 ASan 定向参数，无匹配/error/skip 非零；合成不依赖真实权重，契约见 COMPRESSOR §5，真实入口见本节说明。 |
| `attn.engram` | `tests/attn/test_engram.py`：消费参照、独立期望、门控/舍入错误检出、预检/快照与 Python 环境；契约见 [ENGRAM §1～§3](ENGRAM.md#1-材料与责任边界) |
| `attn.engram.scalar.*` / `attn.engram.ckpt` | 公共完整形状消费、存储/失败/资源/环境，`test_engram_scalar.py` 上级参照对照与协议负控，`test_ckpt_engram.py` 同行字节绑定及身份/协议合成验证；契约见 ENGRAM §4～§5 |
| `attn.swa_attention` | `tests/attn/test_swa_attention.py`：纯 SWA 组合参照、独立接缝期望、窗口与错误接线、预检/快照及环境；契约见 [SWA_ATTENTION](SWA_ATTENTION.md) |
| `attn.swa_sublayer` | `tests/attn/test_swa_sublayer.py`：mHC/RMSNorm 与纯 SWA 子层参照、独立接缝期望、系数/残差错误接线、联合预检/快照、失败交付及环境；契约见 [SWA_SUBLAYER §1～§3](SWA_SUBLAYER.md#1-输入与结果) |
| `block.two_layer_forward` | `tests/block/test_two_layer_forward.py`：双层组合参照及跨层接缝验证，契约见 [TWO_LAYER_FORWARD §1～§2](TWO_LAYER_FORWARD.md#1-输入与连续接线)。可从任意目录以 Python 运行；支持 `--suite all\|combination\|contract\|environment`、重复 `--case`，error/skip/无匹配非零。仅正常 Debug/Release 注册，核对同一入口并复用一次新增套件，不进入 sanitizer scope；无需 C++ build、权重或网络。证据归 P0047，覆盖归 MODEL §4。 |
| `block.two_layer_forward.scalar.*` / `block.two_layer_forward.ckpt` | P0047 公共消费、合同/环境/认证、`test_two_layer_forward_scalar.py` 上级参照对照和 `test_ckpt_two_layer_forward.py` 双层绑定合成验证；构建四个 `df_two_layer_forward_{exec,consumer,contract,ckpt_exec}` 目标。正常及既有 core sanitizer scope，契约见 [TWO_LAYER_FORWARD §3～§4](TWO_LAYER_FORWARD.md#3-c-接口与整体提交)。 |
| `block.layer1_block` | `tests/block/test_layer1_block.py`：layer.1 Engram/纯 SWA 组合参照、独立接缝期望、联合预检/快照、错误接线、失败传播及 Python 环境；契约见 [LAYER1_BLOCK §1～§2](LAYER1_BLOCK.md#1-输入接线与结果) |
| `block.layer1_block.scalar.*` / `block.layer1_block.ckpt` | 完整形状公共消费、存储/失败/资源/环境、`test_layer1_block_scalar.py` 上级参照对照及协议负控、`test_ckpt_layer1_block.py` 同层联合绑定/区间映射/身份合成验证；契约见 LAYER1_BLOCK §3～§4 |
| `block.ratio1_block.scalar.*` | P0065 构建 `df_ratio1_block_{exec,consumer,contract}`，正常/core sanitizer scope 注册七入口；通用 flags 检查器未列新目标，须专项核实际编译命令及 block/attention strict FP 与 sanitizer 标志。三配置执行 consumer/contract/environment/certification，再集中 `python3 -I tests/block/test_ratio1_block_scalar.py --suite all --json --exe <debug> --exe <release> --exe <asan> --asan-exe <same asan> --asan-preload <libasan> --artifacts <new directory>`；一次上级 trace 共享普通/观测和多执行器，各执行器独立续其 state。支持 `all\|parity\|contract\|harness`、重复 `--case`（逐个须命中），空集/error/skip/身份漂移非零，唯一 `P0065_RATIO1_BLOCK_SCALAR_CASES_SUMMARY <json>` 的 success 为布尔值。ASAN/UBSAN 严格选项及预载仅标记 C++ 子进程，父 Python/编译器不预载；raw及外层完整环境0600。真实 TU 变体入口 `python3 -I tests/block/ratio1_block_sensitivity.py --exe <release> --build <release build> --report <new json> --artifacts <new directory>`；同源临时 baseline 及三变体只编临时 TU，定向正式字段变化且正常完成才计检出。原生容量夹具修补可用 `df_ratio1_block_contract --suite contract --from capacity` 仅续失败及未到达段，其他续跑值拒绝。只补失败/缺证/实际受影响项，旧直接回归限 Attention 子层 consumer/contract，不重跑旧参照或旧全量。契约见 [RATIO1_BLOCK §4](RATIO1_BLOCK.md#4-c-接口与整体交付)，覆盖归 MODEL §4，证据/人工关口归 P0065；本阶段不读 checkpoint。[代码] |
| `block.ratio1_block.ckpt` | P0065 `tests/tools/test_ckpt_ratio1_block.py` 的 layer.20 联合合成绑定、完整 FFN 组、同层命名空间与身份门禁；模型完整绑定为384专家，私有合成材料为九专家（形状见 MODEL §4）；构建 `df_ratio1_block_ckpt_exec`，正常/core sanitizer scope 注册。集中运行 `python3 -I tests/tools/test_ckpt_ratio1_block.py --exe <debug> --exe <release> --exe <asan> --asan-exe <same asan> --asan-preload <libasan> --artifacts <new directory> --json`；16 方法，重复 `--case` 逐个须命中，空集/error/skip/身份漂移非零。真实入口 `python3 -I tools/ckpt_ratio1_block.py --checkpoint <snapshot> --reference <reference root> --exe <debug> --exe <release> --exe <asan> --asan-exe <same asan> --asan-preload <libasan> --steps 5 --stage formal --report <new json> --artifacts <new directory>`；`--stage formal` 要求已提交干净检出；`--stage worktree` 明确非正式。两者均完整求值，不能将已有报告改标 formal。昂贵真实对照不进 CTest，已有真实证据的继承与是否重跑按 P0065 的明确授权处理，不由全阶段脚本自动追加重复长验证。[代码]严格 ASAN/UBSAN 与预载仅标记 C++ 子进程；plain conversion 不继承，父 Python 不预载。契约见 [RATIO1_BLOCK §5](RATIO1_BLOCK.md#5-layer20-联合绑定与知识路由)，覆盖归 MODEL §4，证据/人工关口归 P0065。 |
| `block.ratio1_block` | P0065 `tests/block/test_ratio1_block.py` 的组合参照与新增接缝验证，契约见 [RATIO1_BLOCK §1～§3](RATIO1_BLOCK.md)，覆盖归 MODEL §4。运行 `python3 -I <repo>/tests/block/test_ratio1_block.py --suite all --json --summary <new path>`；支持 `all\|reference` 与重复 `--case`（逐个须命中、取并集），未知/空集/error/skip 非零，summary 独占创建、success 为布尔值。仅正常 Debug/Release 注册同一脚本及 `PYTHONDONTWRITEBYTECODE=1`，两个 sanitizer scope 不注册；配置/列举无需 C++ build，两个配置共享一次新增套件结果，不重跑旧套件。参照阶段不读 checkpoint，后续生产与真实绑定另经人工关口。[代码] |
| `block.swa_block` | `tests/block/test_swa_block.py`：首层 Attention/FFN 组合参照、独立残差/pre 接缝期望、联合预检/快照、失败传播、错误接线及环境；契约见 [SWA_BLOCK §1～§3](SWA_BLOCK.md#1-输入与结果) |
| `block.swa_block.scalar.*` / `block.swa_block.ckpt` | 公共消费者、整层存储/失败/资源/环境、`tests/block/test_swa_block_scalar.py` 对照 Block 参照及错误接线/协议负控、`tests/tools/test_ckpt_swa_block.py` 合成联合绑定；契约见 [SWA_BLOCK §4～§5](SWA_BLOCK.md#4-c-生产接口与存储) |
| `attn.swa_sublayer.scalar.*` / `attn.swa_sublayer.ckpt` | 公共消费者、联合存储/失败/资源/环境、`tests/attn/test_swa_sublayer_scalar.py` 直接对照子层参照及错误接线/协议负控、`tests/tools/test_ckpt_swa_sublayer.py` 合成注意力与 hc/norm 绑定；契约见 [SWA_SUBLAYER §4～§5](SWA_SUBLAYER.md#4-c-生产接口与存储) |
| `attn.swa_attention.scalar.*` / `attn.swa_attention.ckpt` | 公共消费者、联合存储/失败/环境、`tests/attn/test_swa_attention_scalar.py` 对照已审参照与错误接线/协议负控、`tests/tools/test_ckpt_swa_attention.py` 合成十三张量绑定及转换；契约见 [SWA_ATTENTION §5～§6](SWA_ATTENTION.md#5-c-生产接口与存储) |
| `attn.sparse_attention.scalar.*` / `attn.sparse_attention.ckpt` | 公共消费者、联合存储/失败与环境、`tests/attn/test_sparse_attention_scalar.py` 对照已审参照及协议负控、`tests/tools/test_ckpt_sparse_attention.py` 合成 sink 绑定；契约见 [SPARSE_ATTENTION §4～§5](SPARSE_ATTENTION.md#4-生产接口工作区与失败) |
| `core.rope.scalar.*` | 公共消费者、存储/失败与环境契约、`tests/core/test_rope_scalar.py` 对照已审参照及执行器负控；生产契约见 [ROPE §3～§4](ROPE.md#3-参照与生产接口) |
| `quant.fp8_linear.scalar.*` | 矩阵公共消费者、存储/环境契约及 `test_fp8_linear_scalar.py` 参照对照、协议负控 |
| `core.attention.scalar.*` | 完整模型形状公共消费者、组合存储/环境契约及 `test_attention_projection_scalar.py` 逐边界对照、错误接线和协议负控 |
| `core.bf16_grouped.scalar.*` | BF16 分组公共消费者、存储/环境契约及 `test_bf16_grouped_linear_scalar.py` 上一级参照对照、舍入与协议负控 |
| `core.attention_output.scalar.*` | 完整模型输出投影公共消费者、联合存储/环境契约及 `test_attention_output_projection_scalar.py` 实际接线、逐边界对照和协议负控 |
| `tools.ckpt_attention_output_projection` / `core.attention_output.ckpt` | `tests/tools/test_ckpt_attention_output_projection.py`：四张量绑定、生产反量化与完整 BF16 转换核验、普通/观测合成集成及身份/协议负控；合成测试不依赖真实权重 |
| `tools.ckpt_attention_projection` / `core.attention.ckpt` | `tests/tools/test_ckpt_attention_projection.py`：独立八张量读取绑定、实际 BF16 norm、对齐、稳定身份与执行器负控；合成测试不依赖真实权重 |
| `core.ffn` | `tests/core/test_ffn.py`：实际 mHC/RMSNorm/完整 MoE 子层组合、独立边界期望、测试侧错误接线、联合快照/拒绝、运行边界注入与环境；契约见 [FFN](FFN.md) |
| `core.ffn.scalar.parity` / `union` / `wiring` / `harness` | `tests/core/test_ffn_scalar.py`：生产组合边界对照 `ref/ffn.py`、联合拒绝、实际组件错误接线与执行器协议负控；只收集新增测试 |
| `core.ffn.scalar.consumer` / `contract` / `environment` | 公共消费者及 `df_ffn_contract`：存储分离、失败提交、尾部、成功无分配与完整 MXCSR；契约见 FFN §4 |
| `tools.ckpt_ffn` / `core.ffn.ckpt` | `tests/tools/test_ckpt_ffn.py`：固定层 FFN 的合成读取绑定、实际 F32/BF16 参数解释、完整专家表映射、生产执行器逐阶段对照与故障负控，不依赖真实权重 |
| `core.mhc.scalar.parity` / `core.mhc.scalar.nonlinear` | `tests/core/test_mhc_scalar.py`：五个生产普通/观测入口逐阶段对照 `ref/mhc.py` 与独立期望，认证与数值边界 |
| `core.mhc.scalar.wiring` / `core.mhc.scalar.sensitivity` / `core.mhc.scalar.harness` | 同驱动检查实际 C++ 结果传递、受控子层与错误接线，以及执行器故障和响应精确形状 |
| `core.mhc.scalar.contract` / `core.mhc.scalar.environment` | `df_mhc_contract`：容量、别名、完整存储变化、提交边界、观测无分配与 MXCSR 矩阵 |
| `core.mhc.scalar.consumer` | `df_mhc_consumer`：仅公共头消费五个生产入口、成功无分配及分配正控 |
| `core.moe` | `tests/core/test_moe.py`：routed 分支的独立聚合、实际路由/专家组合、输入与环境及错误链；契约见 [MOE](MOE.md) |
| `core.full_moe` | `tests/core/test_full_moe.py`：完整 MoE 的实际两支路组合、独立合流与最终转换期望、并集预检、失败及环境；契约见 [MOE §6](MOE.md#6-单-token-完整-moe-参照) |
| `core.full_moe.sensitivity` | `tests/core/full_moe_sensitivity.py`：临时参照源码变体的同例基线与完成调用后的数值检出，区分真实组合和支路输出注入 |
| `core.router.parity` | `tests/core/test_router_parity.py`：生产普通/观测逐阶段对照路由参照与独立边界期望，含除法/sqrt、认证区间与 MXCSR 控制/状态 |
| `core.router.contract` / `core.router.harness` | 同驱动检查预检、容量、别名、失败原子性与认证耗尽，以及执行器/响应故障和 ASan 加毒有效性 |
| `core.router.consumer` / `core.compile_flags` | 公共头独立 C++ 调用、手写结果及成功路径无动态数值存储；按当前 scope 核对 target 编译选项 |
| `core.router.combination` | 生产路由实际编号/权重进入既有专家执行器，核对专家普通/观测结果及错接线数值反例；不聚合 |
| `core.moe.consumer` | 复用公共消费者的 `--moe-only`：生产 routed 单次调用、无动态数值存储、跨组件预检与失败原子性 |
| `core.moe.parity` / `core.moe.harness` | `tests/core/test_moe_scalar.py`：生产普通/私有观测对照 routed 参照，逐步部分和、尾部及协议/故障检出 |
| `core.full_moe.scalar.parity` / `core.full_moe.scalar.contract` | `tests/core/test_full_moe_scalar.py`：生产完整 MoE 对照 P0031 参照，新增合流边界、联合预检、跨支路存储及失败提交保证 |
| `core.full_moe.scalar.environment` / `core.full_moe.scalar.harness` | 同驱动检查普通/观测、成功/拒绝的完整 MXCSR 与协议/执行器故障传播 |
| `core.full_moe.scalar.consumer` | `df_full_moe_consumer`：公共头独立调用、成功无分配及普通/对齐分配正控 |
| `core.full_moe.ckpt` / `tools.ckpt_full_moe` | `tests/tools/test_ckpt_full_moe.py`：固定层完整 MoE 的真实 checkpoint 集成入口，测试专用只读文件映射执行器绑定完整 N 专家表，普通/观测逐边界对照完整 N 的 `ref/full_moe` 参照及独立读取与接线负控；合成运行不依赖真实权重 |
| `quant.compute` | `tests/quant/test_compute.py`：专家 FP8×packed FP4 单输出计算参照的独立逐阶段期望、输入契约、临时副本敏感性与失败传播 |
| `quant.fp8_compute` | `tests/quant/test_fp8_compute.py`：FP8×FP8 单输出点积的独立阶段期望、二维 scale 选行及激活量化组合、输入/环境与定向错误检出；契约见 [COMPUTE §8](COMPUTE.md#8-fp8-块缩放单输出点积) |
| `quant.fp8_dot.consumer` | 公共头独立调用生产 FP8 点积、两种输出、手算结果、只读重叠及成功路径无分配 |
| `quant.fp8_dot.parity` / `quant.fp8_dot.contract` | `tests/quant/test_fp8_compute_parity.py`：生产普通与私有观测对照 P0027 参照及独立期望，输入/存储拒绝、失败原子性、二维选行及生产量化组合 |
| `quant.fp8_dot.environment` / `quant.fp8_dot.harness` | 同驱动检查八模式 MXCSR 控制/状态、阶段与正式结果，以及协议、执行器故障、ASan 加毒有效性与失败传播 |
| `quant.act_quant` | `tests/quant/test_act_quant.py`：BF16 动态激活量化参照的独立逐阶段期望、有限码点穷举、布局与计算组合、临时副本敏感性与失败传播 |
| `quant.codec.parity` | 生产 codec 在默认、向上舍入、FTZ、DAZ 四种 MXCSR 下逐位对照 `ref/` |
| `quant.codec.contract` | 每类输入拒绝、失败时输出不变、格式契约版本 |
| `quant.codec.harness` | 执行器崩溃、退出、乱码、缺响应、缺执行器、协议错误与结果篡改均使驱动失败 |
| `quant.dequant.parity` | 六类给定 scale 反量化、两种输出、合法编码组合和布局边界，在八模式 MXCSR 下对照 `ref/dequant.py` |
| `quant.dequant.contract` | 数据与 scale 的元数据/内容拒绝、两类重叠、失败时输出不变和零元素 |
| `quant.dequant.multiply` | 同一个生产有限 FP32 整数乘法 helper 的私有连接，定向 RNE 边界与固定种子补充，在八模式 MXCSR 下对照 `ref/formats.py` |
| `quant.dequant.harness` | 新协议、私有探针坏请求、执行器及结果故障均传播到进程退出 |
| `quant.compute.parity` | 生产专家分组点积两种输出与私有 trace 的逐阶段结果，在八模式 MXCSR（含状态位预置）下对照 `ref/compute.py`；与 Python oracle 自身的 `quant.compute` 是不同测试 |
| `quant.compute.contract` | 每类长度、内容与容量拒绝，ASan 下读前加毒的元数据拒绝，双向部分重叠拒绝与恰好相邻接受，失败时输出不变 |
| `quant.compute.add` | 同一生产 FP32 加法 helper 的私有连接，定向舍入与 sticky 边界加固定种子补充 |
| `quant.compute.harness` | 计算协议、trace 形状、超宽 token、未知输出模式、加毒有效性与执行器故障均传播到进程退出 |
| `quant.act_quant.parity` | 生产 BF16 动态激活量化输出与全部私有阶段位，在八模式 MXCSR（状态位清空与预置）下对照 `ref/act_quant.py`，含有限码点穷举 |
| `quant.act_quant.contract` | 长度、双输出容量、非有限、实际写入范围重叠、trace 形状与别名拒绝，失败输出不变；精确分配、相邻范围、未使用尾部共享与 ASan 输入加毒 |
| `quant.act_quant.combination` | 执行器内生产量化结果直接供生产分组点积，两种输出对照 Python 量化和计算参照组合 |
| `quant.act_quant.harness` | 量化协议、trace 响应形状、执行器故障与 ASan 加毒有效性均传播到驱动失败 |
| `quant.linear.parity` | 完整 FP32/BF16 输出及工作缓冲对照既有 Python 量化与逐行点积参照组合 |
| `quant.linear.contract` | 矩阵维度、容量、别名与内容拒绝，完整输出及两份工作缓冲的失败原子性、输入和写范围外字节不变 |
| `quant.linear.harness` | 线性协议、执行器故障、布局及结果错误的检出与失败传播 |
| `quant.linear.consumer` | 仅使用公共头和 df_quant 的独立 C++ 调用，手算输出、舍入和矩阵级拒绝；安全构造尺寸溢出 |
| `quant.swiglu.parity` | 生产 SwiGLU 普通/私有 trace 逐阶段对照 `ref/expert.py`；默认环境穷举全部 BF16 gate 编码，定向集合覆盖八模式 MXCSR 与状态位预置，特殊值乘法另对照独立期望 |
| `quant.swiglu.contract` | 等长、容量、有限 route weight、实际写前缀别名、trace 形状/别名、空输入及失败原子性；输入可含非有限 BF16 并按 EXPERT 传播；私有标量探针以 64 位边界计数验证输入/trace 字节计数溢出拒绝 |
| `quant.swiglu.harness` | SwiGLU 协议、响应宽度、执行器故障、输入快照、共享间隙及 ASan 加毒有效性均传播到驱动失败 |
| `quant.swiglu.consumer` | 仅使用公共头和 df_quant 的独立 C++ 调用，手写普通/加权输出、空输入、非有限传播、尾部与拒绝原子性 |
| `quant.expert.parity` | 完整专家普通/私有观测对照 `ref/expert.py`，核对两次量化、双投影、bridge 阶段与 W2；不重复 SiLU 全域证明 |
| `quant.expert.contract` | 三矩阵与工作区预检、输出尾部别名、计数/字节存储探针；区分参数错误全存储不变与 hidden 非有限拒绝的完整 out 不变 |
| `quant.expert.harness` | 完整专家协议、执行器故障、存储快照及 ASan 加毒有效性均传播到驱动失败 |
| `quant.expert.consumer` | 仅使用公共头和 df_quant 的完整专家普通/加权入口、手算结果及拒绝边界 |
| `quant.shared_expert.parity` / `quant.shared_expert.contract` | `tests/quant/test_shared_expert_parity.py`：生产共享专家逐阶段对照 `ref/shared_expert.py`，二维 scale 与三矩阵组合、预检、别名及分层失败保证 |
| `quant.shared_expert.environment` / `quant.shared_expert.harness` | 同驱动检查普通/观测、成功/拒绝的完整 MXCSR、阶段结果及协议/执行器故障传播 |
| `quant.shared_expert.consumer` | 仅使用公共头和 df_quant 的共享专家调用、手写结果、成功无分配与有效写范围 |
| `tools.check_repo` | `tests/tools/test_check_repo.py` |
| `tools.ckpt_inventory` | `tests/tools/test_ckpt_inventory.py`：合成 safetensors 上的每类结构与 index 拒绝、预期比对的缺失/多余/dtype/shape 检出、小配置的手算张量计数与 shape 抽查、扫描计数与逐元素朴素计数一致且不随分块与进程数变化 |
| `tools.ckpt_expert` | `tests/tools/test_ckpt_expert.py`：合成 safetensors 的独立行字节与读取区间期望、权重/scale 配对、错误拒绝、生产组合 parity 和故障传播；通过 `df_quant_exec` 消费原始编码，不依赖真实 checkpoint |
| `tools.ckpt_linear` | `tests/tools/test_ckpt_linear.py`：合成完整 w1 的独立字节和全部读取区间、生产线性全输出与失败传播；不依赖真实 checkpoint |
| `tools.ckpt_expert_mlp` | `tests/tools/test_ckpt_expert_mlp.py`：合成专家完整三矩阵读取、逐阶段生产组合和工具失败传播；不依赖真实 checkpoint |
| `tools.ckpt_shared_expert` | `tests/tools/test_ckpt_shared_expert.py`：FP8 共享三矩阵的独立读取、块 scale 配对、逐阶段生产消费及故障检出；不依赖真实 checkpoint |

mHC/RMSNorm 参照与受控接线可从任意目录执行 `PYTHONDONTWRITEBYTECODE=1 python3 <repo>/tests/core/test_mhc.py` 与 `PYTHONDONTWRITEBYTECODE=1 python3 <repo>/tests/core/test_mhc_wiring.py`，或 configure 后执行 `ctest --test-dir <build> -R '^core\.mhc(\.wiring)?$' --verbose --output-on-failure --no-tests=error`。仅注册于正常 Debug/Release，不扩大 sanitizer scope；无需构建 C++、权重或网络，仅收集新增文件测试，导入旧测试工具不重跑旧套件。环境检查要求 ENV-A，非支持环境直接失败；运行与认证失败必须非零退出。[代码]

FFN 子层参照可从任意目录执行 `PYTHONDONTWRITEBYTECODE=1 python3 <repo>/tests/core/test_ffn.py`，或 configure 后用 `ctest --test-dir <build> -R '^core\.ffn$' --verbose --output-on-failure --no-tests=error`。仅注册正常 Debug/Release，无需 C++ build、权重或网络，不进入 sanitizer scope。驱动支持 `--suite all|combination|contract`（取一项）与重复 `--case <名称片段>`；只收集本文件新增测试，导入既有期望工具不执行旧套件，错误、skip、无匹配均非零退出。环境检查限 ENV-A，边界注入与真实组件组合证据分开；覆盖与验收分别见 MODEL §4、P0037。[代码]

P0038 参照仅需标准库：从任意目录执行 `PYTHONDONTWRITEBYTECODE=1 python3 <repo>/tests/quant/test_fp8_linear.py` 与 `PYTHONDONTWRITEBYTECODE=1 python3 <repo>/tests/core/test_attention_projection.py`，或 configure 后运行 `ctest --test-dir <build> -R '^(quant\.fp8_linear|core\.attention_projection)$' --verbose --output-on-failure --no-tests=error`。仅注册 Debug/Release，无需 C++ build、权重或网络，不进入 sanitizer scope。驱动支持 `--suite`、重复 `--case`，只收集新增测试；错误、skip、无匹配均非零退出。环境限 ENV-A，旧组件证据继承不重跑；覆盖与验收分别见 MODEL §4、P0038。[代码]

P0039 参照仅需标准库：从任意目录执行 `PYTHONDONTWRITEBYTECODE=1 python3 <repo>/tests/core/test_bf16_grouped_linear.py` 与 `PYTHONDONTWRITEBYTECODE=1 python3 <repo>/tests/core/test_attention_output_projection.py`，或 configure 后运行 `ctest --test-dir <build> -R '^core\.(bf16_grouped_linear|attention_output_projection)$' --verbose --output-on-failure --no-tests=error`。仅注册 Debug/Release，无需 C++ build、权重或网络，不进入 sanitizer scope；驱动支持 `--suite` 与重复 `--case`，只收集新增测试，错误、skip、无匹配均非零退出。环境限 ENV-A；旧组件与 P0038 证据继承，不重跑旧套件或真实验收。完整模型形状用受控接线探针，小尺寸完成实际数值求值；覆盖与验收分别见 MODEL §4、P0039。[代码]

P0040 参照入口为 `PYTHONDONTWRITEBYTECODE=1 python3 <repo>/tests/core/test_rope.py`，可从任意目录运行；支持 `--suite all|numeric|wiring|contract|environment` 与重复 `--case <片段>`，错误、skip、无匹配均非零退出。`core.rope` 仅注册正常 Debug/Release，命令为 `ctest --test-dir <build> -R '^core\.rope$' --verbose --output-on-failure --no-tests=error`；纯 Python 标准库，无需构建 C++、权重或网络，不进入 sanitizer scope。运行仅收集新增套件，不重跑旧组件或真实权重验收；覆盖与证据分别见 MODEL §4、P0040。[代码]

P0041 参照可从任意目录执行 `PYTHONDONTWRITEBYTECODE=1 python3 <repo>/tests/attn/test_sparse_attention_math.py` 与 `PYTHONDONTWRITEBYTECODE=1 python3 <repo>/tests/attn/test_sparse_attention.py`；后者支持 `--suite all|numeric|contract|environment` 与重复 `--case <片段>`，无匹配非零退出，两套件均拒绝 skip。仅注册正常 Debug/Release，configure 后可用 `ctest --test-dir <build> -R '^attn\.sparse_attention(\.math)?$' --verbose --output-on-failure --no-tests=error`；纯 Python 标准库，无需 C++ build、权重或网络，不进入 sanitizer scope。只运行新增套件，旧组件及旧真实权重验收不重跑；覆盖与证据分别见 MODEL §4、P0041。[代码]

P0042 参照可从任意目录执行 `PYTHONDONTWRITEBYTECODE=1 python3 <repo>/tests/attn/test_swa_attention.py`，支持 `--suite all|combination|contract|environment` 与重复 `--case <片段>`，错误、skip、无匹配均非零退出。`attn.swa_attention` 仅注册正常 Debug/Release，configure 后可用 `ctest --test-dir <build> -R '^attn\.swa_attention$' --verbose --output-on-failure --no-tests=error`；纯 Python 标准库，无需 C++ build、权重或网络，不扩大 sanitizer scope。两个配置使用同一 Python 入口，可仅核对注册并复用一次完整新增套件结果；只导入既有独立期望 helper，不收集或重跑旧套件。小尺寸执行真实组件链，完整模型形状仅作受控接线探针，运行域注入与真实可达证据分开；覆盖与审议归 MODEL §4、P0042。[代码]

P0043 参照入口为 `PYTHONDONTWRITEBYTECODE=1 python3 <repo>/tests/attn/test_swa_sublayer.py`，可从任意目录运行；支持 `--suite all|combination|contract|environment` 与重复 `--case <片段>`，错误、skip、无匹配均非零退出。`attn.swa_sublayer` 仅注册正常 Debug/Release，configure 后可用 `ctest --test-dir <build> -R '^attn\.swa_sublayer$' --verbose --output-on-failure --no-tests=error`；纯 Python 标准库，无需 C++ build、权重或网络，不进入 sanitizer scope。两个配置核对同一 Python 入口并复用一次完整新增套件结果，不重跑旧套件；小尺寸真实链、完整模型受控接线和运行域注入分别标记，覆盖与审议归 MODEL §4、P0043。[代码]

P0055 生产增量只构建上表三个目标。核对三配置编译选项及六入口注册后，CTest 精确运行 `^attn\.candidate_indexer\.scalar\.(consumer|contract|environment)$`，再从任意目录一次执行 `PYTHONDONTWRITEBYTECODE=1 python3 <repo>/tests/attn/test_candidate_indexer_scalar.py --suite all --exe <debug-exec> --exe <release-exec> --exe <asan-exec> --asan-exe <asan-exec> --asan-preload <libasan> --artifacts <new directory> --json`，同材料的新上级结果供普通/trace 与各执行器共享。源码变体单独执行 `tests/attn/candidate_indexer_sensitivity.py --exe <Release exec> --build <Release build> --report <new json> --artifacts <new directory>`，只编译临时真实源码副本，正确基线及错误变体均须完成求值，定向正式字段或接缝差异才算检出。受影响的既有 Full 仅定向回归，不重跑已审参照、旧长证明或真实权重；测试协议不是加载器。[代码]

P0055 真实集成增量仅另构建 `df_candidate_indexer_ckpt_exec`；核对三配置编译选项与 `^attn\.candidate_indexer\.ckpt$` 精确注册后，一次执行 `PYTHONDONTWRITEBYTECODE=1 python3 <repo>/tests/tools/test_ckpt_candidate_indexer.py --exe <debug-ckpt-exec> --exe <release-ckpt-exec> --exe <asan-ckpt-exec> --asan-exe <asan-ckpt-exec> --asan-preload <libasan> --artifacts <new directory> --json`，同材料上级与主成功报告共享，修复只补受影响方法。正式离线入口为 `PYTHONDONTWRITEBYTECODE=1 python3 <repo>/tools/ckpt_candidate_indexer.py <snapshot> --exe <debug-ckpt-exec> --exe <release-ckpt-exec> --json <new report.json> --artifacts <new directory>`；支持重复 `--exe`，要求新进程、已提交干净检出、完整模型形状及独占新报告/目录，且输出不能位于 checkpoint 内。每步实际正式行追加、同输入生成 qr 并检索，默认五步；一次新组合参照共享普通/trace 与各配置。仅按十个 descriptor 区间读取/映射，保存原始请求/退出/stdout/stderr 与源码/载荷/输入/执行器身份；内部 worktree 证据明确非正式，不由 CLI 提供 dirty 绕过。真实运行不进 CTest，不重跑已审参照或旧真实验收；测试协议不作生产加载器。[代码]

P0047 生产增量只构建上表四目标，CTest 精确筛选 `^block\.two_layer_forward\.scalar\.(consumer|contract|environment|certification)$`，另选正常配置 `^bb\.compile_flags$`、core sanitizer 配置 `^core\.compile_flags$`，避免同时匹配正常配置的两个同义入口。两个新增 Python 驱动各以 `--suite all` 运行一次，重复 `--exe` 汇集 Debug/Release，`--asan-exe` 追加 sanitizer 执行器，搭配 `--asan-preload <g++ -print-file-name=libasan.so>`；预载仅指定 C++ 子进程或直接 C++ 合同命令，不给 Python/CTest/编译器整体预载。三配置共用各位置的一次新参照，不重跑已审参照套件；受影响旧参数检查只定向回归。[代码]

P0047 离线入口为 `python3 <repo>/tools/ckpt_two_layer_forward.py <snapshot> --exe <debug>/tests/block/df_two_layer_forward_ckpt_exec --exe <release>/tests/block/df_two_layer_forward_ckpt_exec --json <new-report.json>`，`--hash-ids` 可提供有序行号。正式 CLI 要求新进程、已提交干净检出、完整模型形状、独占新报告且位于 checkpoint 外；内部 worktree/synthetic 不替代正式证据。两层分别转换 wo_a、完整对照后复用，工具链与新参照按源码加载并核 live 身份；只映射 descriptor 区间、只读选定 Engram 行/同行 scale，不整表加载。正式真实运行不进 CTest，待生产审议后集中执行；覆盖归 MODEL §4，证据及关口归 P0047。[代码]

P0046 参照入口为 `PYTHONDONTWRITEBYTECODE=1 python3 <repo>/tests/block/test_layer1_block.py`，可从任意目录运行；支持 `--suite all|combination|contract|environment` 与重复 `--case <片段>`，错误/skip/无匹配非零退出。`block.layer1_block` 仅注册正常 Debug/Release，configure 后可用 `ctest --test-dir <build> -R '^block\.layer1_block$' --verbose --output-on-failure --no-tests=error`；只需 Python 标准库及 ENV-A，不需 C++ build、权重或网络。两配置核对注册并复用一次新增套件结果，不进入 sanitizer scope、不收集导入的旧测试。小尺寸真实数值、完整模型受控接线及边界注入的覆盖区分只归 MODEL §4，证据和人工关口归 P0046。[代码]

P0046 生产增量构建 `df_layer1_block_exec df_layer1_block_consumer df_layer1_block_contract df_layer1_block_ckpt_exec`，适用 Debug/Release 与既有 core ASan+UBSan。CTest 可筛选 `^(block\.layer1_block\.(scalar\.|ckpt$)|(bb|core)\.compile_flags$)`；避免重复参照时只跑 consumer/contract/environment/certification 与编译选项，再各运行一次 `tests/block/test_layer1_block_scalar.py --suite all`、`tests/tools/test_ckpt_layer1_block.py --suite all`，用重复 `--exe` 汇集 Debug/Release。两个驱动的 `--asan-exe` 均为追加执行器，搭配 `--asan-preload <g++ -print-file-name=libasan.so 的结果>`，不要同时把同一 ASan 路径列入 `--exe`；预载仅作用于指定 C++ 子进程，不给 Python/CTest/编译器整体预载。C++ 的 `--suite certification` 与 scalar 同名 suite 可定向复验两个预算来源；不扩大 sanitizer scope，不重跑已审参照或旧昂贵验收。[代码]

P0046 固定层离线入口为 `PYTHONDONTWRITEBYTECODE=1 python3 <repo>/tools/ckpt_layer1_block.py <snapshot> --exe <debug>/tests/block/df_layer1_block_ckpt_exec --exe <release>/tests/block/df_layer1_block_ckpt_exec --json <new-report.json>`，可用 `--hash-ids '<有序十进制列表或 JSON>'` 提供显式行号。正式 CLI 要求新进程、已提交干净检出、完整模型形状及一次新参照，报告在 checkpoint 外独占创建；内部 worktree/synthetic 不替代 formal_clean。仅按所选行读取表字节，其他载荷按 descriptor 区间映射，不能因共 shard 映射整张表。保留原始/转换载荷与实际源码/模块/执行器身份，支持代码闭包不等于全仓执行溯源；缺材料、协议或身份故障非零退出、不 skip。正式真实消费不进 CTest，待生产获审后集中运行，契约见 LAYER1_BLOCK §4，覆盖与验收归 MODEL §4、P0046。[代码]

P0045 的新增运行入口如下，环境限 ENV-A，数值/存储规则只见 [ENGRAM](ENGRAM.md)，覆盖与审议归 MODEL §4、P0045。[代码]

- **参照**：`PYTHONDONTWRITEBYTECODE=1 python3 <repo>/tests/attn/test_engram.py`，支持 `--suite all|combination|contract|environment`、重复 `--case <片段>`，错误/skip/无匹配非零退出。CTest 名为 `attn.engram`，只注册正常 Debug/Release；两配置核对注册并复用一次新增数值结果，不重跑旧套件。
- **生产增量**：构建 `df_engram_exec df_engram_consumer df_engram_contract df_engram_ckpt_exec`。CTest 可筛选 `^(attn\.engram\.(scalar\.|ckpt$)|(bb|core)\.compile_flags$)`；节约重复参照时，只跑 consumer/contract/environment 和编译选项，再各运行一次 `tests/attn/test_engram_scalar.py --suite all`、`tests/tools/test_ckpt_engram.py`，用重复 `--exe <path>` 汇集 Debug/Release/core ASan+UBSan。不扩大 sanitizer scope。ASan 运行同时提供 `--asan-preload <g++ -print-file-name=libasan.so 的结果>`：scalar 驱动以 `--asan-exe <path>` 标记已列入 `--exe` 的路径；checkpoint 合成驱动的 `--asan-exe <path>` 会追加执行器，应只用 `--exe` 列 Debug/Release，避免重复追加 ASan。预载仅作用于指定 C++ 子进程，不得给 Python、CTest 或编译器整体预载。私有小尺寸 parity 与完整形状公共消费者分别记证据，不替代真实权重。
- **真实消费**：以新进程执行 `PYTHONDONTWRITEBYTECODE=1 python3 <repo>/tools/ckpt_engram.py <snapshot> --exe <debug>/tests/attn/df_engram_ckpt_exec --exe <release>/tests/attn/df_engram_ckpt_exec --json <new-report.json>`；可用 `--hash-ids '<有序十进制列表或 JSON>'` 指定行号，缺省为工具显式配方，不证明 token 选择。要求已提交干净检出、完整形状与一次新参照，报告在 checkpoint 外且独占创建；缺材料/协议/身份故障非零退出。仅取选定表行及必要投影/门控权重，不整表加载；所选行原始指纹、实际模块源码和每个执行器边界身份均保留，工具的支持代码哈希闭包不等于全仓库执行溯源。昂贵真实消费不进 CTest，仅在合成与审阅稳定后集中运行；未变路径继承既有证据，不重跑旧全量、旧真实验收或将运行成本当性能结论。

P0044 参照入口为 `PYTHONDONTWRITEBYTECODE=1 python3 <repo>/tests/block/test_swa_block.py`，可从任意目录运行；支持 `--suite all|combination|contract|environment` 与重复 `--case <片段>`，错误、skip、无匹配均非零退出。`block.swa_block` 仅注册正常 Debug/Release，configure 后可用 `ctest --test-dir <build> -R '^block\.swa_block$' --verbose --output-on-failure --no-tests=error`；纯 Python 标准库，无需 C++ build、权重或网络，不进入 sanitizer scope。两个配置核对同一 Python 入口并复用一次完整新增套件结果，不重跑旧套件；小尺寸实际双子层链、完整模型形状受控接线及运行域注入分开，覆盖与审议归 MODEL §4、P0044。[代码]

P0044 生产增量只构建 `df_swa_block_exec`、`df_swa_block_consumer`、`df_swa_block_contract`、`df_swa_block_ckpt_exec` 及其库依赖，适用 Debug/Release 与既有 core ASan+UBSan，不新增 sanitizer scope。可用 `ctest --test-dir <build> -R '^(block\.swa_block\.(scalar\.|ckpt$)|(bb|core)\.compile_flags$)' --verbose --output-on-failure --no-tests=error`，或 CTest 仅运行 consumer/contract/environment 与编译选项，再各运行一次支持重复 `--exe` 的 `tests/block/test_swa_block_scalar.py --suite all`、`tests/tools/test_ckpt_swa_block.py` 汇集各配置。同输入上级 Block 参照复用，不重跑已审参照或旧真实验收；私有生产形状只缩小矩阵，heads/head_dim、窗口与 RoPE 宽度保持模型值。私有预算只影响 SWA 指数认证，不称 mHC/RMSNorm/RoPE 认证耗尽；跨半层别名测试为代表类，不称逐全部前缀穷举。`df_swa_block_contract --suite seam` 可仅运行真实 hc_post 生成 BF16 Inf 后交给公开 FFN 的受控有限域拒绝，默认 contract 也包含该项；此为组件接缝，不称完整 Attention/Block 全链可达，Block KV 延后交付另由实际 runtime 失败验证。[代码]

P0044 固定层离线入口为 `PYTHONDONTWRITEBYTECODE=1 python3 <repo>/tools/ckpt_swa_block.py <snapshot> --exe <debug>/tests/block/df_swa_block_ckpt_exec --exe <release>/tests/block/df_swa_block_ckpt_exec --json <new-report.json>`。正式 CLI 要求已提交干净检出、完整模型形状和新参照求值，不使用期望缓存；内部工作树运行明确标记 `stage_worktree_nonformal`，不代替正式验收。联合绑定 layer.0 两半层及完整专家表，同一人工残差/pre/历史贯穿 Block，三个正式结果与两个新增接缝对照一次参照。保留原始/转换载荷、输入与源码/执行器身份，缺材料或协议/身份故障非零退出；完整契约见 SWA_BLOCK §5，覆盖与验收归 MODEL §4、P0044。[代码]

P0043 生产增量只构建 `df_swa_sublayer_exec`、`df_swa_sublayer_consumer`、`df_swa_sublayer_contract`、`df_swa_sublayer_ckpt_exec` 及其库依赖。适用 Debug/Release 与既有 core ASan+UBSan；用 `ctest --test-dir <build> -R '^(attn\.swa_sublayer\.(scalar\.|ckpt$)|(bb|core)\.compile_flags$)' --verbose --output-on-failure --no-tests=error`，或由 CTest 仅运行公共消费、存储/环境与编译选项后，各运行一次支持重复 `--exe` 的 `tests/attn/test_swa_sublayer_scalar.py --suite all`、`tests/tools/test_ckpt_swa_sublayer.py` 汇集各配置。同输入子层参照复用，不重跑已审参照或旧真实验收；私有生产形状只缩减矩阵，heads/head_dim 保持模型值。测试侧 SWA 认证预算只影响内部 sparse-attention 指数，不控制 mHC/RMSNorm/RoPE；不将其耗尽传播称为上述组件的认证耗尽。[代码]

P0043 固定层离线入口为 `PYTHONDONTWRITEBYTECODE=1 python3 <repo>/tools/ckpt_swa_sublayer.py <snapshot> --exe <debug>/tests/attn/df_swa_sublayer_ckpt_exec --exe <release>/tests/attn/df_swa_sublayer_ckpt_exec --json <new-report.json>`。正式入口要求已提交干净检出和完整模型求值，内部工作树运行标记 `stage_worktree_nonformal`，不代替正式验收。绑定注意力与新增 hc/norm 材料，按实际存储 dtype 解码；人工残差、显式非默认 pre 与历史实际进入新子层。记录原始/转换载荷和源码/执行器身份，三个正式结果及子层边界对照一次参照，缺材料或协议/身份故障非零退出；完整契约见 SWA_SUBLAYER §5，覆盖与验收归 MODEL §4、P0043。[代码]

P0042 生产增量只构建 `df_swa_attention_exec`、`df_swa_attention_consumer`、`df_swa_attention_contract`、`df_swa_attention_ckpt_exec` 及其生产库依赖；适用 Debug/Release 与既有 core ASan+UBSan，不扩大 scope。可用 `ctest --test-dir <build> -R '^(attn\.swa_attention\.(scalar\.|ckpt$)|(bb|core)\.compile_flags$)' --verbose --output-on-failure --no-tests=error`，或只经 CTest 运行公共消费、存储/环境和编译选项，再用两个 Python 驱动各一次、重复 `--exe` 比较全部配置：`tests/attn/test_swa_attention_scalar.py --suite all --exe <exec> [--exe <exec>]`、`tests/tools/test_ckpt_swa_attention.py --exe <ckpt-exec> [--exe <ckpt-exec>]`。同输入上一级参照按输入复用，不重跑已审参照或旧真实验收；私有测试仅缩小矩阵尺寸，heads/head_dim、窗口与 RoPE 宽度保持模型形状。[代码]

P0042 固定层离线入口为 `PYTHONDONTWRITEBYTECODE=1 python3 <repo>/tools/ckpt_swa_attention.py <snapshot> --exe <debug>/tests/attn/df_swa_attention_ckpt_exec --exe <release>/tests/attn/df_swa_attention_ckpt_exec --json <new-report.json>`。正式 CLI 要求已提交干净检出，无 dirty 绕过参数；内部工作树验证明确标记 `stage_worktree_nonformal`，不替代正式验收。完整原始绑定、生产转换 wo_a 的全量参照对照、输入/历史及源码/执行器身份均保留，数值参照一次供普通/观测和多执行器共享；缺材料、协议、载荷或源码身份漂移均非零失败。人工历史不构成真实缓存轨迹，覆盖和证据分别见 MODEL §4、P0042。[代码]

P0041 生产增量只构建 `df_sparse_attention_exec`、`df_sparse_attention_consumer`、`df_sparse_attention_contract`、`df_sparse_attention_ckpt_exec` 及其生产库依赖，运行 `ctest --test-dir <build> -R '^(attn\.sparse_attention\.(scalar\.|ckpt$)|(bb|core)\.compile_flags$)' --verbose --output-on-failure --no-tests=error`。适用正常 Debug/Release 与既有 core ASan+UBSan；不新增 scope、不运行上段参照或旧真实验收。Python 驱动为 `PYTHONDONTWRITEBYTECODE=1 python3 <repo>/tests/attn/test_sparse_attention_scalar.py --exe <build>/tests/attn/df_sparse_attention_exec --suite all`；测试专用协议 `sparse-attention-v1` 不作生产模型加载器。[代码]

P0041 固定 sink 离线入口为 `PYTHONDONTWRITEBYTECODE=1 python3 <repo>/tools/ckpt_sparse_attention.py <snapshot> --exe <build>/tests/attn/df_sparse_attention_ckpt_exec --json <new-report.json>`，可重复 `--exe` 比较多个执行器；`--reference` 只指定 inventory 使用的官方配置镜像，不替换本仓数值参照。正式 CLI 要求已提交干净检出，无 dirty 绕过开关；内部工作树验证报告须标为非正式阶段证据，不能替代干净验收。只读取固定 sink 的完整载荷，与人工 Q/KV/索引求值；缺材料、协议或身份稳定性故障非零退出、不 skip。覆盖与验收证据分别见 MODEL §4、P0041。[代码]

P0040 生产增量只构建 `df_rope_exec`、`df_rope_consumer`、`df_rope_contract`，运行 `ctest --test-dir <build> -R '^core\.(rope\.scalar\.|compile_flags$)' --verbose --output-on-failure --no-tests=error`；适用正常 Debug/Release 与既有 core ASan+UBSan，环境沿用 §3，quant-only 无新增适用目标。Python 驱动为 `PYTHONDONTWRITEBYTECODE=1 python3 <repo>/tests/core/test_rope_scalar.py --exe <build>/tests/core/df_rope_exec --suite all`，支持 `parity|numeric|wiring|harness` 与重复 `--case`；不重跑上段参照或旧真实验收。执行器为测试专用 `rope-v1` 协议，不是模型加载器。[代码]

P0039 生产增量仅构建 `df_bf16_grouped_linear_exec`、`df_bf16_grouped_linear_consumer`、`df_bf16_grouped_linear_contract`、`df_attention_output_projection_exec`、`df_attention_output_projection_consumer`、`df_attention_output_projection_contract` 与 `df_attention_output_projection_ckpt_exec`。运行 `ctest --test-dir <build> -R '^(core\.(bf16_grouped\.scalar\.|attention_output\.|compile_flags$)|tools\.ckpt_attention_output_projection$)' --verbose --output-on-failure --no-tests=error`；适用 Debug/Release 与既有 core ASan+UBSan scope，环境沿用 §3。quant-only 无新增生产入口，不扩大 scope；不复跑已审参照、旧全量或旧真实验收。[代码]

P0039 固定层离线入口为 `PYTHONDONTWRITEBYTECODE=1 python3 <repo>/tools/ckpt_attention_output_projection.py <snapshot> --exe <debug>/tests/core/df_attention_output_projection_ckpt_exec --exe <release>/tests/core/df_attention_output_projection_ckpt_exec --json <new-report.json>`。正式入口要求已提交干净检出，报告必须位于 checkpoint 外且为新文件，无 dirty 绕过选项。生产反量化先生成临时 BF16 `wo_a`，完整载荷逐块对照反量化参照后，供普通/观测与多执行器复用；组合参照按同一输入只计算一次。保留原始/转换后载荷、输入、源码/执行器身份及 stdout/stderr，身份漂移、缺材料、转换或协议故障非零退出、不 skip。真实验收仅在合成与静态审阅稳定后集中运行；工具交付与合成通过不代表真实快照已验收，契约见 ATTENTION_PROJECTION §9，覆盖及证据分别归 MODEL §4、P0039。[代码]

P0038 生产增量先构建 `df_fp8_linear_exec`、`df_fp8_linear_consumer`、`df_fp8_linear_contract` 及 `df_attention_projection_exec`、`df_attention_projection_consumer`、`df_attention_projection_contract`、`df_attention_projection_ckpt_exec`；点积核心提取的定向回归另需 `df_quant_exec`。随后运行 `ctest --test-dir <build> -R '^(quant\.fp8_linear\.scalar\.|core\.attention\.|tools\.ckpt_attention_projection$|quant\.fp8_dot\.(parity|contract|environment)$|(bb|quant|core)\.compile_flags$)' --verbose --output-on-failure --no-tests=error`。Debug/Release 使用全部新增目标；既有 quant/core sanitizer 配置分别只构建本域新增目标并核对对应编译选项，环境沿用 §3，不扩大 scope。仅运行新增及实际修改影响的回归，不重跑已验收参照或旧全量。[代码]

P0038 固定层真实权重离线入口：`PYTHONDONTWRITEBYTECODE=1 python3 <repo>/tools/ckpt_attention_projection.py <snapshot> --exe <debug>/tests/core/df_attention_projection_ckpt_exec --exe <release>/tests/core/df_attention_projection_ckpt_exec --json <new-report.json>`。必须以新 Python 进程运行，不预加载 reference/loader 模块；完整源码、执行器、checkpoint/reference 配置与所选 shard 身份在验证窗口内保持稳定。报告须为 checkpoint 外的新文件；缺材料、协议/执行器错误或身份漂移均非零退出、不 skip。人工有限 BF16 输入的参照只计算一次，供普通/观测及重复 `--exe` 复用；在合成与审阅稳定、已提交干净检出后集中运行，不作为日常增量或性能基准。绑定契约见 ATTENTION_PROJECTION §5，覆盖与验收归 MODEL §4、P0038。[代码]

P0037 生产增量构建 `cmake --build <build> --target df_ffn_exec df_ffn_consumer df_ffn_contract df_ffn_ckpt_exec`，然后运行 `ctest --test-dir <build> -R '^(core\.ffn\.scalar\.|core\.ffn\.ckpt$|tools\.ckpt_ffn$|core\.compile_flags$)' --verbose --output-on-failure --no-tests=error`。适用 Debug/Release 与既有 `cpu-asan-core`，sanitizer 环境沿用 §3；该筛选不运行旧组件全套、FFN 参照套件及旧真实权重验收。数值参照按输入复用，生产环境检查沿用 MHC 的硬件异常屏蔽前提，核对舍入、独立 FTZ/DAZ 与 sticky 初值组合。新增测试和真实快照验收分开，后者按下述离线入口执行；覆盖与审议证据归 MODEL §4、P0037。[代码]

P0036 生产增量先构建 `cmake --build <build> --target df_mhc_exec df_mhc_consumer df_mhc_contract`，再运行 `ctest --test-dir <build> -R '^(core\.mhc\.scalar\.|core\.compile_flags$)' --verbose --output-on-failure --no-tests=error`。适用 Debug/Release 与既有 `cpu-asan-core`；sanitizer 环境沿用 §3，不扩大 quant-only scope、不重跑上段参照套件。Python 驱动可单跑 `PYTHONDONTWRITEBYTECODE=1 python3 <repo>/tests/core/test_mhc_scalar.py --exe <build>/tests/core/df_mhc_exec --suite all`，支持 `--suite parity|nonlinear|wiring|sensitivity|harness`（取一项）与 `--case <名称片段>`；错误、skip、无匹配、执行器或响应故障均非零退出。生产源码变体门禁单独运行 `PYTHONDONTWRITEBYTECODE=1 python3 <repo>/tests/core/mhc_scalar_sensitivity.py --build-dir <build> --report <new-report.json>`，要求该构建的编译数据库与生产静态库，在临时副本编译新域变体，只有完成求值后的数值差异计作检出，不进入每次 CTest。以上均不需要权重、GPU 或网络，契约只见 [MHC §6](MHC.md#6-生产-c-scalar)，覆盖与证据分别归 MODEL §4、P0036。[代码]

计算参照与动态激活量化参照的全部必选验收也可单独运行；从源码目录外运行时使用脚本绝对路径。两者仅依赖标准库，不初始化 Torch/TileLang/CUDA，不依赖目标机、权重、设备 dump 或网络；错误结果、异常或 skip 使命令非零退出。验证方法与契约分别以 [COMPUTE](COMPUTE.md) 与 [ACTQUANT](ACTQUANT.md) 为唯一来源。[代码][实测]

```bash
PYTHONDONTWRITEBYTECODE=1 python3 tests/quant/test_compute.py
PYTHONDONTWRITEBYTECODE=1 python3 tests/quant/test_act_quant.py
```

单专家参照可从任意目录用 `PYTHONDONTWRITEBYTECODE=1 python3 <repo>/tests/quant/test_expert.py` 独立运行，或 configure 后执行 `ctest --test-dir <repo>/build/cpu-debug -R '^quant\.expert$' --output-on-failure --no-tests=error`（Release 换对应目录），无需 C++ 构建、权重或网络。仅收集该文件测试，导入既有测试模块只复用独立期望函数。环境探针限 ENV-A 的 glibc x86_64，其他平台会 skip，不能据此宣称完整验收；异常屏蔽及 sticky 边界见 [EXPERT §3](EXPERT.md#3-特殊值失败与环境)。[代码][实测]

路由参照与合成专家接口测试仅注册在 Debug/Release，不扩大 quant-only ASan 范围。从任意目录使用下列绝对路径命令；第一条只依赖标准库，第二条必须提供已构建的执行器，缺失或执行故障失败而不 skip。两者仅收集本文件测试，不重跑所导入模块的旧验收；环境探针要求 ENV-A，非支持环境失败。数值及 sticky 边界见 [ROUTER §3](ROUTER.md#3-拒绝与环境)。[代码]

```bash
PYTHONDONTWRITEBYTECODE=1 python3 <repo>/tests/core/test_router.py
PYTHONDONTWRITEBYTECODE=1 python3 <repo>/tests/core/test_router_expert.py --exe <repo>/build/cpu-debug/tests/quant/df_quant_exec
ctest --test-dir <repo>/build/cpu-debug -R '^core\.router(\.expert)?$' --output-on-failure --no-tests=error
```

Release 换对应目录。上述参照接口测试复用 `df_quant_exec`，只执行所选专家，不聚合输出；P0024 的生产路由使用独立 `df_core_exec`，不改变原命令语义。[代码]

P0027 FP8 点积新增验收从任意目录执行 `PYTHONDONTWRITEBYTECODE=1 python3 <repo>/tests/quant/test_fp8_compute.py`。配置 Debug/Release 后用 `ctest --test-dir <repo>/build/cpu-debug -R '^quant\.fp8_compute$' --output-on-failure --no-tests=error`（Release 换对应目录），无需 C++ build；只收集该新增套件，旧测试模块仅提供独立期望构件。仅依赖标准库，不需要权重、GPU 或网络，错误、异常、skip 与缺依赖均非零退出；环境探针要求 ENV-A，调用窗口内仅采集环境，恢复后核对阶段与结果。临时源码变体和测试侧错映射检出不改工作树，分类证据归 P0027；两种 sanitizer scope 不新增本套件。[代码]

P0028 生产 FP8 点积构建 `df_quant_exec df_fp8_dot_consumer` 后，以 `ctest --test-dir <build> -R '^quant\.(fp8_dot\.(consumer|parity|contract|environment|harness)|compile_flags)$' --verbose --output-on-failure --no-tests=error` 运行增量验证。使用 Debug/Release 及既有 `cpu-asan` quant scope；后者沿用 §3 的 ASan/UBSan 环境，不扩大到 core 或 Python 参照套件。驱动可用 `PYTHONDONTWRITEBYTECODE=1 python3 <repo>/tests/quant/test_fp8_compute_parity.py --exe <build>/tests/quant/df_quant_exec --suite parity|contract|environment|harness` 单跑（`--suite` 取其中一项）；只采集新增测试，不重跑导入模块的旧套件，缺依赖、执行故障与 skip 均失败。公共与私有入口契约只见 [COMPUTE §8.5](COMPUTE.md#85-生产-c-scalar)，定向临时变体与增量证据归 P0028。[代码]

P0025 routed 分支参照仅依赖标准库，不需要 C++ 执行器、权重或网络。从任意目录执行 `PYTHONDONTWRITEBYTECODE=1 python3 <repo>/tests/core/test_moe.py`；配置 Debug/Release 后可用 `ctest --test-dir <repo>/build/cpu-debug -R '^core\.moe$' --output-on-failure --no-tests=error`（Release 换对应目录），无需 build。只采集新增测试，导入旧模块仅复用期望与构造，不重跑旧验收；非 ENV-A、异常、错误或 skip 均失败，不扩大两种 sanitizer scope。数值及环境边界只见 [MOE](MOE.md)。[代码]

P0031 完整 MoE 参照使用 `PYTHONDONTWRITEBYTECODE=1 python3 <repo>/tests/core/test_full_moe.py` 与 `PYTHONDONTWRITEBYTECODE=1 python3 <repo>/tests/core/full_moe_sensitivity.py` 独立运行。配置 Debug/Release 后，以 `ctest --test-dir <build> -R '^core\.full_moe(\.sensitivity)?$' --verbose --output-on-failure --no-tests=error` 只执行新增两入口；无需 C++ build、权重或网络，不进入两种 sanitizer scope。导入旧测试仅复用独立期望和构造；错误、异常、skip 或缺依赖均非零退出，环境探针要求 ENV-A。敏感性只在临时源码副本注错，普通/trace 必须完成调用后产生数值差异，正式源码不变；注入支路输出的边界证据与真实组合分开记录。契约与环境沿用 [MOE §6](MOE.md#6-单-token-完整-moe-参照)，覆盖归 MODEL §4，证据归 P0031。[代码]

生产路由增量验证使用下列命令；所有路径从源码目录外运行时换绝对路径。`cpu-asan-core` 同 §3 的 sanitizer 环境，但 scope 为 core，不扩大原 `cpu-asan` 的 quant-only 注册。[D][代码]

```bash
cmake --preset cpu-debug
cmake --build --preset cpu-debug --target df_core_exec df_router_consumer df_quant_exec
ctest --preset cpu-debug -R '^core\.(router\.(consumer|parity|contract|harness|combination)|compile_flags)$' --output-on-failure --no-tests=error
cmake --preset cpu-asan-core
cmake --build --preset cpu-asan-core --target df_core_exec df_router_consumer
ctest --preset cpu-asan-core --output-on-failure --no-tests=error
PYTHONDONTWRITEBYTECODE=1 python3 tests/core/router_sensitivity.py
```

Release 换 `cpu-release`。`test_router_parity.py --exe <df_core_exec> --suite parity|contract|harness` 可单跑；`--suite combination` 另须 `--expert-exe <df_quant_exec>`。P0024 的路由至专家接口组合复用既有专家执行器；P0026 的 routed 请求在 core 执行器中直接调用生产组合入口。敏感性脚本仅在临时源码副本编译变体，独立运行、不进入 CTest、不修改工作树或冻结数据。契约见 [ROUTER §6](ROUTER.md#6-生产-cpu-scalar)，证据归 P0024。[代码]

生产 routed 分支复用 `df_core_exec` 与公共消费者，不重跑上游 oracle 套件。Debug/Release 及 `cpu-asan-core` 构建 `df_core_exec df_router_consumer` 后，用 `ctest --test-dir <build> -R '^core\.(moe\.(consumer|parity|harness)|compile_flags)$' --output-on-failure --no-tests=error` 运行新增测试；`cpu-asan` 的 quant-only 注册不变。`PYTHONDONTWRITEBYTECODE=1 python3 <repo>/tests/core/test_moe_scalar.py --exe <build>/tests/core/df_core_exec --suite environment` 单独检查组合入口的 MXCSR 控制/状态模式；驱动仅收集自身新增测试，缺失执行器、异常或 skip 均失败。私有观测与存储保证见 [MOE §5](MOE.md#5-生产-cpu-scalar)，错误链与增量证据归 P0026。[代码]

P0032 完整 MoE 生产入口构建 `df_full_moe_exec df_full_moe_consumer` 后，以 `ctest --test-dir <build> -R '^core\.(full_moe\.scalar\.(consumer|parity|contract|environment|harness)|compile_flags)$' --verbose --output-on-failure --no-tests=error` 执行增量验证；适用 Debug/Release 与既有 `cpu-asan-core`，后者使用 §3 的 sanitizer 环境，不扩大 quant-only scope。驱动可用 `PYTHONDONTWRITEBYTECODE=1 python3 <repo>/tests/core/test_full_moe_scalar.py --exe <build>/tests/core/df_full_moe_exec --suite parity|contract|environment|harness` 单跑（取一项），只收集新增套件；缺执行器、错误及 skip 均失败。生产源码敏感性用 `PYTHONDONTWRITEBYTECODE=1 python3 <repo>/tests/core/full_moe_scalar_sensitivity.py --build-dir <build> --json-out <new-report.json>` 单独运行，复用 Ninja 构建配置，在临时目录编译变体，不修改正式源码、不进入每次 CTest；只把完成调用后的正式 BF16 差异计为检出。契约见 [MOE §7](MOE.md#7-完整-moe-生产-cpu-scalar)，覆盖归 MODEL §4，证据归 P0032。[代码]

生产量化套件由上述三种 CPU preset 的 CTest 运行，也可单独调用驱动；各脚本的 `--suite` 见测试清单。临时生产变体敏感性单独运行，不进入每次 CTest，证据见对应 P。以下命令不需要权重或 GPU；源码目录外运行时将脚本与执行器路径换成绝对路径。[代码]

```bash
PYTHONDONTWRITEBYTECODE=1 python3 tests/quant/test_act_quant_parity.py --exe build/cpu-release/tests/quant/df_quant_exec --suite parity
PYTHONDONTWRITEBYTECODE=1 python3 tests/quant/act_quant_sensitivity.py
PYTHONDONTWRITEBYTECODE=1 python3 tests/quant/test_swiglu_parity.py --exe build/cpu-release/tests/quant/df_quant_exec --suite parity
PYTHONDONTWRITEBYTECODE=1 python3 tests/quant/swiglu_sensitivity.py
```

P0021 的 CMake 依赖变更时运行 `tools/gen_silu_table.py`，在 `build/<preset>/generated/df/quant/silu_table.h` 生成 65,536 项私有表；生成器只依赖标准库与 `ref/expert.py`，校验固定 little-endian 表字节 SHA-256，摘要不符或任一码点无法认证时构建失败。生成头不入库，运行时不加载 Python 或表文件。`test_swiglu_parity.py` 的默认 parity 穷举全部 BF16 gate code；16 种 MXCSR 状态只运行定向集合，不重复全域穷举。[D][代码]

**真实 checkpoint 核对**不进 CTest（依赖本机快照与约 510 GB 数据），在仓库根目录执行；`<snapshot>` 为 HF 快照目录，本机为 `/mnt/pfs/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash/snapshots/2cba9e42aa026125f3ed06c6d98c1db82f7ca027`。[代码][实测]

```bash
python3 tools/ckpt_inventory.py <snapshot> --json build/ckpt.json --inventory build/ckpt.tsv
python3 tools/ckpt_inventory.py <snapshot> --scan --jobs 96 --progress --json build/ckpt-scan.json
```

第一条核对配置文件与镜像逐字节相同、shard 结构、index 与独立预期；第二条另做全量编码扫描，读完全部载荷，`--jobs` 按可用核心设置。退出码 0 表示全部检查通过，1 表示有检查失败，2 表示用法或 I/O 错误；JSON 与 TSV 是生成物，写入 git-ignore 的 `build/` 或 `scratch/`。结构规则 pin 于 `huggingface/safetensors@e246a256`；预期只由 `third_party/reference/inference/config.json` 与官方构造代码生成，每条规则的源码行号随 TSV 输出。工具仅依赖标准库，要求小端主机，码点分类经 `ref/formats`。结果归档于 [MODEL §2](MODEL.md#2-结构与格式) 的 [ckpt] 事实。[代码][实测]

**真实专家权重消费**由 `tools/ckpt_expert.py` 显式执行；验收过程见 [P0018](../plan/p0018-checkpoint-expert-consumption.md)，验证链边界见 [MODEL §4](MODEL.md#4-精确性链条)。先按清点工具的结构、index、配置与独立预期核对全部头部，再只读取 `layers.0.ffn.experts.0` 的 w1/w3/w2 各首、中（`N // 2`）、末输出行及对应 scale，保留完整 K 维。张量偏移、dtype、shape 与名称配对错误、越界或短读均失败；不扫描其他权重载荷，不修改 checkpoint。[代码]

```bash
python3 tools/ckpt_expert.py <snapshot> --exe build/cpu-release/tests/quant/df_quant_exec --json build/ckpt-expert.json
```

输入为工具内固定整数位构造的 `mixed`、`group_ramp` 两组有限 BF16 模式，各矩阵独立运行。激活普通/trace、点积阶段与直接生产缓冲组合两类输出均对照既有 Python 参照；有限值、零与 Inf 按位比较，NaN 按 COMPUTE 分类比较。工具复用仓库测试协议连接，不是生产加载器或新的数值 oracle；执行器失败与计算拒绝不能算作 parity 通过。[代码]

成功 JSON 记录快照 revision、源码 SHA/VERSION/dirty、实测运行环境、执行器路径与 SHA256、输入构造和原始位指纹、每段载荷的张量名/文件/绝对字节偏移/长度/SHA256、比较计数及两类输出。源码身份与执行器指纹分别记录，不能据前者推定任意外部二进制的构建身份。报告以独占创建写入，拒绝覆盖已有目标或写入 checkpoint 目录；复跑须指定新报告名。退出码 0 表示通过，1 表示验证失败，2 表示参数或 I/O 错误；缺权重不 skip。`--reference` 仅用于指定结构核对的配置来源，正式快照验证使用默认只读镜像。报告属生成物，不入库。[代码]

**完整专家线性验证**由 `tools/ckpt_linear.py` 执行。工具复用上述结构检查与行读取，仅消费 `layers.0.ffn.experts.0.w1` 的完整权重和 scale；每个 `mixed`/`group_ramp` 输入由生产线性入口计算完整 FP32/BF16 向量，对照 Python 量化与逐行点积参照组合。[代码]

```bash
python3 tools/ckpt_linear.py <snapshot> --exe build/cpu-release/tests/quant/df_quant_exec --json build/ckpt-linear.json
PYTHONDONTWRITEBYTECODE=1 python3 tests/quant/test_linear_parity.py --exe build/cpu-release/tests/quant/df_quant_exec --suite parity
PYTHONDONTWRITEBYTECODE=1 python3 tests/quant/linear_sensitivity.py
```

`ckpt_linear.py` 的报告记录与覆盖保护沿用上述约束，另含整矩阵载荷指纹、全部行读取区间、完整输出及比较计数；失败定位到输入与输出行。生产契约见 [COMPUTE §7](COMPUTE.md#7-单-token-专家线性层)，验证边界见 [MODEL §4](MODEL.md#4-精确性链条)。线性测试驱动的 `--suite` 为 `parity`、`contract` 或 `harness`；别名构造与验收证据见 [P0019](../plan/p0019-expert-linear-scalar.md)。[代码]

`linear_sensitivity.py` 在临时源码副本中验证生产变体检出，门禁见 P0019。该命令需要 C++ 编译器（可用 `--cxx` 指定），不进入每次 CTest，不改工作树或冻结数据。[代码]

**完整专家三矩阵验证**由 `tools/ckpt_expert_mlp.py` 独立执行，复用既有结构校验和有界行读取，固定 `layers.0.ffn.experts.0` 的完整 w1/w3/w2。人工输入沿用上述模式，并覆盖省略/显式外部权重；普通与观测入口均完成生产调用，阶段对照 `ref/expert.py`，报告保留全部载荷区间、输入/载荷指纹、身份和比较结果。报告写入保护、缺权重失败及退出码沿用上述工具约束，旧行消费和 w1-only 工具语义不变。[代码]

```bash
python3 tools/ckpt_expert_mlp.py <snapshot> --exe build/cpu-release/tests/quant/df_quant_exec --json build/ckpt-expert-mlp.json
PYTHONDONTWRITEBYTECODE=1 python3 tests/quant/test_expert_parity.py --exe build/cpu-release/tests/quant/df_quant_exec --suite parity
PYTHONDONTWRITEBYTECODE=1 python3 tests/quant/expert_sensitivity.py
```

离线工具可重复传入 `--exe`，同一次载荷读取与 oracle 阶段结果供多个执行器分别验证，报告逐执行器记录身份与比较，不建立持久期望缓存。完整专家驱动的 `--suite` 为 `parity`、`contract` 或 `harness`；敏感性在临时副本中变更组合接线，不改工作树。契约见 [EXPERT §6](EXPERT.md#6-生产完整专家)，覆盖边界见 [MODEL §4](MODEL.md#4-精确性链条)，验收证据见 [P0022](../plan/p0022-expert-scalar.md)。[代码]

**共享专家三矩阵验证**使用 `tools/ckpt_shared_expert.py`，固定 `layers.0.ffn.shared_experts` 完整 w1/w3/w2，按 [EXPERT §7](EXPERT.md#7-单-token-fp8-共享专家) 的 FP8 布局读取，不沿用 FP4 行 scale 假设。每个 `mixed`/`group_ramp` 输入仅计算一次 `ref/shared_expert.py` trace，供普通/观测及重复 `--exe` 比较复用；报告含全部读取区间、完整载荷及各阶段指纹，身份、报告保护和退出码沿用上述约束。覆盖见 MODEL §4，证据归 [P0033](../plan/p0033-checkpoint-shared-expert.md)。[代码]

```bash
python3 tools/ckpt_shared_expert.py <snapshot> --exe build/cpu-debug/tests/quant/df_quant_exec --exe build/cpu-release/tests/quant/df_quant_exec --json build/ckpt-shared-expert.json
ctest --test-dir <build> -R '^tools\.ckpt_shared_expert$' --verbose --output-on-failure --no-tests=error
```

**固定层完整 MoE 真实组合**使用 `tools/ckpt_full_moe.py` 与测试专用 `df_full_moe_ckpt_exec`，读取 `layers.0.ffn` 的 `gate.weight`/`gate.bias`、完整 routed 专家表及共享专家三矩阵。执行器只读映射真实载荷，保留生产全表预检；参照直接调用 `ref/full_moe.py` trace，须整体物化全部专家，不能按实际所选专家估算内存。每个人工输入计算一次参照，供普通/观测及重复 `--exe` 比较；只有所选 routed 专家参与数值求值。报告分别记录整文件映射、张量绑定、参照侧与数值侧唯一载荷、累计读取字节，并保留读取区间和指纹。报告保护、退出码及源码外绝对路径调用沿用上述约束。覆盖见 [MODEL §4](MODEL.md#4-精确性链条)，证据归 [P0034](../plan/p0034-checkpoint-full-moe.md)。[代码]

```bash
python3 tools/ckpt_full_moe.py <snapshot> --exe build/cpu-debug/tests/core/df_full_moe_ckpt_exec --exe build/cpu-release/tests/core/df_full_moe_ckpt_exec --json build/ckpt-full-moe.json
ctest --test-dir <build> -R '^tools\.ckpt_full_moe$' --verbose --output-on-failure --no-tests=error
```

**运行成本与复跑策略**：本入口是昂贵离线验收，不计入日常增量，也不得作为引擎性能结论。合成套件（Debug/Release 的 `tools.ckpt_full_moe` 与 core sanitizer 的 `core.full_moe.ckpt`）可随时复跑；真实快照组合只在合成与静态审阅稳定后按需完整运行一次，无根据不得重跑。未触及权重解释、路由、MoE 计算路径及 `ref/` 参照的变更，按工具、执行器与 `ref/` 文件指纹继承既有真实证据；改变任一相关路径时必须定向重验，不能一律跳过。ENV-A 实测：双配置正式 CLI 单次墙钟 8,002 s（约 133 min，取自 [P0034](../plan/p0034-checkpoint-full-moe.md) 的 `end.json`，无阶段计时），运行期进程观察内存约 115 GiB（非精确峰值，同一观察方法）。[实测]

`core.full_moe.ckpt` 在既有 core ASan+UBSan scope 注册，`tools.ckpt_full_moe` 只在 CPU Debug/Release 注册使用当前构建的执行器；均不扩大 quant 专用 sanitizer 范围。[代码]

**固定层 FFN 真实组合**使用 `tools/ckpt_ffn.py` 与 `df_ffn_ckpt_exec`，在上述完整 MoE 绑定基础上消费 `layers.0.hc_ffn_fn/base/scale` 和 `ffn_norm.weight`，mHC 参数按实际 F32/BF16 存储解释并拓宽。固定人工残差及显式非 identity incoming pre，直接调用完整 `ref/ffn.py` 参照；归一化结果实际决定路由，旧 MoE 输入的选择与输出不能复用为真值。同一输入只计算一次参照，供普通/观测及重复 `--exe` 使用；报告保留读取/映射边界、身份、输入/载荷指纹及逐阶段元素数、两侧位序列指纹和比较结果。路径采用测试专用编码，报告须在 checkpoint 外且独占创建；缺权重、执行器或协议/比较故障非零退出。[代码]

```bash
python3 <repo>/tools/ckpt_ffn.py <snapshot> --exe <debug-build>/tests/core/df_ffn_ckpt_exec --exe <release-build>/tests/core/df_ffn_ckpt_exec --json <new-report.json>
```

从源码目录外运行时上述路径均取绝对路径。真实验收沿用昂贵离线策略，在合成与静态审阅稳定、已提交干净检出后集中执行；不得用合成通过替代，也不为未变的旧组件另跑全套。`tools.ckpt_ffn`（Debug/Release）和 `core.ffn.ckpt`（既有 core sanitizer）只运行合成文件，不触及真实载荷；实际验收状态与证据归 [P0037](../plan/p0037-ffn-sublayer-closure.md)。[代码]

`tools.ckpt_expert`、`tools.ckpt_linear`、`tools.ckpt_expert_mlp` 与 `tools.ckpt_shared_expert` 只在 CPU Debug/Release 注册，使用临时合成文件与当前构建的执行器；不扩大 quant 专用 sanitizer 范围。源码目录外运行上述入口时，脚本、快照、执行器和报告目标均使用绝对路径。[代码]

`quant.compute`、`quant.fp8_compute`、`quant.act_quant`、`quant.expert` 与 `quant.shared_expert{,.sensitivity}` 注册在 quant 专用 scope 返回之后，只进入全量 CPU Debug/Release，不扩大 sanitizer 范围。生产 `quant.swiglu.*` 位于 quant 子树，进入三种 CPU preset；全域 gate 穷举仅在 parity 的默认 MXCSR 子步骤执行一次。`quant.act_quant` 的浮点环境探针用标准库 `ctypes` 调用 glibc `fegetenv`/`fesetenv`，按 Linux x86_64 的 `fenv_t` 布局设置并核对 MXCSR；该主机探针不宣称支持其他平台，不 skip 或要求临时编译辅助库。[代码]

`cpu-asan` 注册 quant 子树的生产套件及 `quant.compile_flags`，包括 FP8 点积和共享专家的 consumer/parity/contract/environment/harness；编译选项检查覆盖 df_quant、df_quant_exec 与该 scope 的全部公共 consumer。Python oracle 的 `quant.compute` 与 `quant.act_quant` 不在其中。经协议调用的 quant 套件通过 `$<TARGET_FILE:df_quant_exec>` 定位执行器，非共享缓冲区按精确长度分配，使越界访问对 ASan 可见；私有乘法、加法、SwiGLU 计数与逐阶段观测探针直接调用库中同一 helper 或计算核心，不将其加入公共 API。该执行器以十六进制逐行承载 shape 与各份原始编码，只是测试连接，不是生产序列化或 pack 格式。[代码][实测]

SwiGLU 与完整专家的同类型别名由公共入口或同核心 trace 入口验证；无法合法同时构造 BF16/FP32 数组的混型交叠，仅调用生产共用的私有 byte-range 存储校验。该探针要求其他元数据合法，否则按协议错误退出，不把非法 typed span 或响应解析失败作为拒绝证据；完整专家的阶段拒绝与存储负控证据见 P0022。[代码]

**八模式 MXCSR**（各契约页以此名引用）：默认、向上、向下、向零舍入、FTZ、DAZ、FTZ+DAZ 与解除溢出掩码。执行器或探针回报设置，并在每次被测调用前后核对完整 MXCSR，包含拒绝与异常路径，stdio 在核对窗口外；声明"状态位预置"的套件另在每种模式下分别预置状态位清空与置满。生产 `core.router.parity` 的定向集合也覆盖上述控制模式及两种状态位初值。`quant.dequant.{parity,multiply}`、`quant.compute.parity`、`quant.act_quant`、生产 `quant.act_quant.{parity,contract,combination}`、`quant.linear.{parity,contract}`、`quant.swiglu.{parity,contract}` 与 `quant.expert.{parity,contract}` 的定向集合使用八模式，`quant.codec.parity` 只用默认、向上舍入、FTZ、DAZ 四种。量化库和捕获其异常的执行器不得带 `-fno-exceptions`，两个编译选项检查 profile 按 target 检查此项，不将其扩为全仓规则或约束未来 SIMD/CUDA 热路径。[D][代码][实测]

共享专家参照用 `PYTHONDONTWRITEBYTECODE=1 python3 <repo>/tests/quant/test_shared_expert.py` 独立运行；`--suite` 可选 `numeric`、`validation`、`environment`、`harness` 或默认 `all`，仅收集本文件测试，缺依赖、错误与 skip 非零退出。配置后以 `ctest --test-dir <build> -R '^quant\.shared_expert(\.sensitivity)?$' --verbose --output-on-failure --no-tests=error` 仅执行新增两入口，无需 C++ 构建、权重或网络。敏感性也可单独运行 `python3 <repo>/tests/quant/shared_expert_sensitivity.py`，在临时源码副本注错并输出 JSON 差异，正式源码不变。环境探针限 ENV-A，按 [EXPERT §3/§7](EXPERT.md#7-单-token-fp8-共享专家) 的异常屏蔽前提使用四种舍入与四种 FTZ/DAZ 组合、两种 sticky 初值；允许 Decimal 新增状态，不使用解除溢出掩码模式。契约只见 EXPERT §7，覆盖只见 MODEL §4，证据归 [P0029](../plan/p0029-shared-expert-oracle.md)。[代码]

生产共享专家构建 `df_quant_exec df_shared_expert_consumer` 后，以 `ctest --test-dir <build> -R '^(quant\.shared_expert\.(consumer|parity|contract|environment|harness)|(bb|quant)\.compile_flags)$' --verbose --output-on-failure --no-tests=error` 执行 P0030 增量验证；`cpu-asan` 沿用 §3 的 quant-only scope 与 sanitizer 环境。驱动可用 `PYTHONDONTWRITEBYTECODE=1 python3 <repo>/tests/quant/test_shared_expert_parity.py --exe <build>/tests/quant/df_quant_exec --suite parity|contract|environment|harness` 单跑（取一项），仅收集新增测试；`python3 <repo>/tests/quant/shared_expert_scalar_sensitivity.py` 单独编译临时生产变体，不进入 CTest、不修改工作树。参照敏感性与生产敏感性为不同入口；生产契约只见 [EXPERT §7.3](EXPERT.md#73-生产-cpu-scalar)，覆盖归 MODEL §4，证据归 P0030。[代码]

`bb.*` 工件只在 `tests/cpu/build_baseline/`，是构建基线的测试件，不是引擎模块。[代码] 仓库检查 `tools/check_repo.py` 仍按 AGENTS.md 工作流独立执行，不由 CTest 替代。
