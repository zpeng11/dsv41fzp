---
id: P0087
title: CPU 常驻线程池、多核扩展与剩余计算热点并行化
status: completed
created: 2026-12-02
updated: 2026-12-03
decisions: [D0061, D0062, D0063]
followups: []
---

## 意图

落地 D0063 定义的 `src/platform/` 常驻 CPU 线程池与亲和策略，消除逐次 `pthread_create/join` 开销，并将并行扩展至 `head`、`attention_body`、`shared_expert` 与 `engram` `wkv`，实现 ENV-A 单路（29 物理核）与双路（58 物理核）扩展。全部新路径默认关闭且相对已验证 C++ scalar 逐位一致，为后续 `src/kernels/cpu/` AVX-512F/VNNI（`K-E6`）提供底座。

## 验收

- [x] **常驻池与适配层**：按 D0063 在 `src/platform/` 实现 `df_platform`（不改动 `include/df/`），满足惰性创建、显式 joinable、`EAGAIN` 调用线程回退、热路径零分配、短自旋后休眠、嵌套串行降级、每批 MXCSR 传播、异常升序重抛、退出干净 `pthread_join` 与 `DF_CPU_AFFINITY`（`off`/`physical`/`numa:<id>`/`list:<cpus>`）。`src/quant/row_parallel.h` 在 `DF_CPU_THREADPOOL=1` 时路由常驻池，关闭时保持既有 P0082/P0085 行为。
- [x] **剩余热点并行化**（开关均默认关闭，单行/单头标量算术与舍入顺序不变）：
  - `head`：`src/block/model_io.cpp`（`run_model_head` 行并行，`DF_HEAD_PARALLEL=1`）；
  - `attention_body`：`src/attn/sparse_attention.cpp`（64 头并行，覆盖全部 40 层）及 `full_indexer.cpp`/`reindex_indexer.cpp`（行评分并行，`DF_ATTENTION_PARALLEL=1`）；
  - `shared_expert`：`src/quant/shared_expert.cpp`（`linear`/`linear_core` 行并行，`DF_SHARED_EXPERT_PARALLEL=1`）；
  - `engram` `wkv`：`src/attn/engram.cpp`（`wkv` 行并行，`DF_ENGRAM_PARALLEL=1`）。
- [x] **逐位正确性（C++ scalar 为参照）**：按 [MODEL §4](../docs/MODEL.md#4-精确性链条) 以已验证 C++ scalar（开关关闭）对照开启侧，**不触发单线程 Python 真实权重参照（`tools/ckpt_check.py`）或全模型 Python 推理**：
  - `tests/platform/` 验证池复用（多批次仅建 `N-1` 线程）、detached 默认属性、部分/全量 `EAGAIN` 回退、嵌套调用、异常升序重抛、[BUILD §7.2](../docs/BUILD.md#72-八模式-mxcsr) 16 态 MXCSR 及亲和解析；
  - `tests/platform/test_cpu_parallel_parity.py` 复用既有小尺寸执行器（`expert`/`fp8_linear`/`bf16_grouped_linear`/`shared_expert`/`engram`/`sparse_attention`/`full_indexer`/`reindex_indexer`/`model_io`/`model_runner` `test_shape` 4 步），覆盖 `workers ∈ {1,2,3,4,7,16,29,64}`、非整除分片与 `workers > items`，关/开逐位一致；
  - 真实权重 4 步 `Hello world`（`df_model_run`，capacity=4，generate=3）：3/29/58 物理核开启常驻池与全部 P0087 开关，完整 logits SHA-256、token IDs 与文本与已验证 C++ 基线逐位一致；
  - 既有 `quant.expert.parallel` 与 `block.encoder_group.contract` 在池关闭下原样通过。
- [x] **性能与 AB/BA 门禁**：归档 `bench/results/<日期>-p0087-cpu-threadpool/`（含 `version`/`git_sha`/`dirty`/`lscpu`/亲和/RSS/命令），持 `/tmp/dsv41fzp-benchmark.lock`，固定 `DF_EXPERT_PRODUCT_LOOKUP=1`、`DF_MODEL_PROFILE=0`、新进程、不驱逐页缓存：微基准（池 vs 逐次创建与 1/3/8/16/29/58 核曲线）；端到端 4 步 AB/BA（`off/on/on/off`）覆盖同 3 核池对照无回退，以及 P0085 3-worker 基线 vs 单路 29 核（`numa:0`）与双路 58 核（`physical`），全部四跑 logits/token/文本一致且开启侧 `model_seconds` 与 `wall_seconds` 中位数均严格降低；另单次 `DF_MODEL_PROFILE=1` 记录优化后组件归因。
- [x] **黄金回归与收尾**：`tests/platform/`、既有线程探针、真实 4 步 C++ 关/开 logits 对照、Debug/Release 全量 CTest、`cpu-asan`（`df_platform`+`quant`）与 `cpu-asan-core` 零泄漏/零 UB、`compile_flags` 与 `check_repo --strict` 零错误；收尾更新 [BUILD](../docs/BUILD.md) §3/§4/§7 与 [STATUS](STATUS.md)。

边界：仅改 `src/platform/`、`src/quant/{CMakeLists.txt,row_parallel.h,shared_expert.cpp}`、`src/core/CMakeLists.txt`、`src/attn/{CMakeLists.txt,sparse_attention.cpp,full_indexer.cpp,reindex_indexer.cpp,engram.cpp}`、`src/block/{CMakeLists.txt,model_io.cpp}`、根 `CMakeLists.txt`、`tests/platform/`、`tests/CMakeLists.txt`（增 `platform`）及 `bench/`；不触碰 `include/df/`、`src/program/`、`serve/`、`tools/`、`bench/prompts/`、`tests/artifact/` 与 `ref/`。设计细节见 `scratch/p0087-boundary-design.md`。

## 证据

- 实现：`211908d`；测试：`tests/platform/{cpu_thread_pool_test.cpp,test_cpu_parallel_parity.py}`（含 16 态 MXCSR、`fork`、唤醒回归与 10 执行器关/开逐位一致）。
- 回归：Release 229/229、Debug 229/229、`cpu-asan` 52/52（158 s）、`cpu-asan-core` 122/122 零泄漏/零 UB，`compile_flags` 与 `check_repo --strict` `E=0 W=0`。
- 实测（[P0087 记录](../bench/results/2026-12-03-p0087-cpu-threadpool/README.md)）：`211908d` 58 核模型中位数 807.868→169.293 s（4.77×，墙钟 212.288 s），微基准 29/58 核 compute 28.64×/50.78×，`routed_experts` 占 63.18%；3/29 核同码修复前 1.42×/4.49×；全部 18 跑 logits SHA-256 一致。

## 收尾

- 验收或停止依据：全部 5 项验收通过，按 D0062 直接对照 C++ scalar 无 Python 真实权重重算。
- 知识处置：已更新 [BUILD](../docs/BUILD.md) §3.6/§4/§7、[D0063](decisions/d0063-cpu-threadpool-contract.md) 与 [STATUS](STATUS.md)。
- 剩余义务：无；后续 `routed_experts` AVX-512F/VNNI 微核另开 P。
