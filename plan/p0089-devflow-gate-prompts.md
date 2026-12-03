---
id: P0089
title: D0062 验证门禁落地、CTest 黄金并行分片与冻结基准提示词集
status: completed
created: 2026-12-02
updated: 2026-12-03
decisions: [D0061, D0062]
followups: []
---

## 意图

落地 [D0062](decisions/d0062-cpu-accel-verification-chain.md) 的下游 CPU 加速验证契约与慢测并行化策略，建立冻结基准提示词语料库 `bench/prompts/` 及清单校验，并定稿可选路由/Engram trace 导出接口契约。完成后收尾全量 `ctest -j` 墙钟显著下降，后续线程池、SIMD/VNNI（`K-E6`）与 serving 工作项具备统一的 C++ scalar 对照门禁与冻结评测输入。

## 验收

- [x] **D0062 文档与门禁同步**：用户确认接受 D0062 及 `AGENTS.md` 验证条文后，更新 [MODEL §4](../docs/MODEL.md#4-精确性链条) 与 [BUILD §3、§7](../docs/BUILD.md#7-测试清单)，明确下游 CPU 加速（位精确与非位精确两档）以 C++ scalar 关/开为直接参照、不重跑单线程 Python 真实权重参照，并登记分片 `golden` 与 `COST` 调度规则；`tools/check_repo.py` 维持零放宽，确认 `--audit --strict` 无误报。
- [x] **CTest `golden` 无损分片与并行提速**：按 `scratch/p0089-boundary-design.md` 清单拆分 `tests/` 下单体慢测（已有 `--suite` 的 Python 参照测试、`encoder/decoder/ratio2/model_forward` 组链与合成 checkpoint 场景、`encoder_group_contract` 与 SWA/layer1/two_layer MXCSR 合同、`swiglu.harness` 及 `artifact.model_runner.test_shape` 消费/缓存），并为重项配置 CTest `COST`。不删除任何断言、MXCSR 模式或场景；记录同机同 `-j` 并发度下拆分前后 Debug/Release 全量 CTest 实测墙钟，确认 `*-fast` 仍排除 `golden` 且保持分钟级。
- [x] **冻结基准提示词语料 `bench/prompts/`**：建立首批冻结语料与 `bench/prompts/manifest.json`（SHA-256、字节长、类别与编解码参数），覆盖五类场景：短文本（含 `Hello world` 既有基线锚点与中文短文）、代码、多轮对话、DSML 工具调用（兼容 `tools/text_codec.py`）与长上下文 needle 检索（跨 SWA-128 与 top-512 边界）。新增 CTest `tools.bench_prompts`（`tests/tools/test_bench_prompts.py`），校验清单完整性、全目录文件 SHA-256 与编解码兼容性，不依赖模型权重。合入关口按 `P0008` 惯例确认首次冻结区 `W`。
- [x] **路由/Engram trace 导出契约定稿（不改 `src/program/`）**：在 `docs/BUILD.md`（或交接契约节）与 `scratch/p0089-boundary-design.md` 固化可选 `--trace FILE`（NDJSON `df_model_run.trace/1`，覆盖 40 层 top-6 专家路由与层 1/14 的 24 路 Engram 行号，默认关闭零开销、独占创建）及 IPC 扩展字段，交接至 W2（`P0088`）扩展缝或后续专项 P 实现。
- [x] **黄金回归**：本项零数值路径改动（不触碰 `src/`），按 `D0061` / `D0062` 不触发真实权重 Python 参照。验收执行 `tools.check_repo`、`tools.bench_prompts`、拆分后 Debug/Release 全量 CTest 与受影响组级 ASan（`cpu-asan` 含 `quant.swiglu.harness`、`cpu-asan-core` 含拆分合同与 artifact 测试），以及 `python3 tools/check_repo.py --range <base>..HEAD`（E=0，合入关口人工确认首次冻结区 `W`）。

### 工作树边界与合并顺序

本工作树（W3：`p0089-devflow-gate-prompts`）只修改 `plan/decisions/d0062*`、`plan/p0089*`、`tests/`（分片与 `test_bench_prompts.py`）、`tools/ckpt_specs/{encoder_forward,decoder_forward}.py`（仅 `--scenario` 参数）、`bench/prompts/` 与相关 `docs/`；**不触碰** `src/platform/`、`src/quant/`、`src/attn/`、`src/block/`（W1 `P0087`）以及 `src/program/`、`serve/`、`tools/text_generate.py`（W2 `P0088`）。推荐合并序：`D0062` → `P0089`（W3）→ `P0087`（W1）→ `P0088`（W2），详见 `scratch/p0089-boundary-design.md`。

## 证据

- **D0062 与门禁**：`D0062` 已合入 `main`（`2a2d074`）；`docs/MODEL.md` §4 与 `docs/BUILD.md` §1–§3/§3.6/§7 已同步；`tools/check_repo.py` 未改，`tools.check_repo` 88/88 PASS，`--range 2a2d074..HEAD` E=0（仅首次 `bench/prompts/` 冻结 1 条预期 W），`--audit` E=0。
- **黄金分片与全量回归（ENV-A，`0.1.86+dirty`，`-j 24`，并行开发态）**：
  - CTest `225→299`（`golden 43→115`，`fast 182→184`）；静态核对确认 618 unittest、2×14 Python / 3×32 C++ MXCSR 及 2 encoder + 3 decoder 场景无损保留。
  - Release `2,122.93→1,359.51 s`（-35.96%）；Debug `1,589.34 s`（P0085 为 `3,612.54 s`）；`cpu-release-fast` 184/184 = `74.20 s`；`cpu-debug-fast` 184/184 = `391.59 s`。
  - 参照缓存（`tests/tools/ref_cache.py`，`tools.ref_cache` 8/8 PASS，C++ 实时运行）：`model_forward.parity` 冷 `137.79`→温 `26.89 s`；`model_runner.test_shape` 冷 `333.19`→温 `63.20 s`。
  - ASan/UBSan（ENV-A 局部 C++ `LD_PRELOAD` + `use-after-poison` exit 86 探针）：`cpu-asan` 49/49（`163.47 s`）；`cpu-asan-core` 三批精确并集 84/84（seams 43 + groups 27 + model-artifact 14）。
- **冻结语料与 trace 契约**：`bench/prompts/manifest.json`（6 文件 / 5 类）通过 `tools.bench_prompts`（负控 6/6 + 合成词表 + `third_party/reference/tokenizer.json`，needle 5,339 tokens，前/后缀 2,668/2,663）；trace 契约落地 `docs/BUILD.md` §3.6。

## 收尾

- 验收或停止依据：五项验收通过；零 `src/` 数值改动，按 `D0061`/`D0062` 不触发真实权重 Python 参照；分片无损且全量与组级 ASan 通过。
- 知识处置：同步 `docs/MODEL.md` §4、`docs/BUILD.md` §1–§3/§3.6/§7 与 `plan/STATUS.md`。
- 剩余义务：合入关口确认首次 `bench/prompts/` 冻结区 W；`--trace` 与 IPC 扩展交接至 `P0088` 或后续专项。
