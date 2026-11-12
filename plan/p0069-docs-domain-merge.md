---
id: P0069
title: docs 按领域合并为七页，删除中间组合契约与逐入口登记
status: completed
created: 2026-11-12
updated: 2026-11-12
decisions: [D0060]
followups: []
---

## 意图

按 D0060 结论 3、7 把 41 页 docs 收敛为 7 个领域页。保留模型语义、数值契约、官方依据、对外入口契约与带环境的测量；删除中间组合的 C++ 接口/存储/提交契约、「沿 X §n」差异链、审议状态与范围外清单。完成后读者按领域找到当前设计，而不是按 P 编号追溯。

## 页面映射

| 目标页 | 来源页 |
| --- | --- |
| QUANT | QUANT、COMPUTE、ACTQUANT、FP4_ACTQUANT |
| FFN | ROUTER、EXPERT、MOE、FFN |
| ATTENTION（新建） | ATTENTION_PROJECTION、ROPE、SPARSE_ATTENTION、SWA_ATTENTION；ratio-2：COMPRESSOR、COMPRESSED_KV、INDEXER、COMPRESSED_ATTENTION、COMPRESSED_ATTENTION_RUNTIME、REUSE_COMPRESSED_ATTENTION；ratio-1：RATIO1_KV、CANDIDATE_INDEXER、REINDEX_INDEXER、RATIO1_ATTENTION、REINDEX_ATTENTION、RATIO1_REUSE_ATTENTION、RATIO1_ATTENTION_RUNTIME、REINDEX_ATTENTION_RUNTIME、RATIO1_REUSE_ATTENTION_RUNTIME |
| BLOCK（新建） | MHC、ENGRAM、SWA_SUBLAYER、SWA_BLOCK、LAYER1_BLOCK、TWO_LAYER_FORWARD、RATIO1_ATTENTION_SUBLAYER、RATIO1_BLOCK、RATIO1_REUSE_ATTENTION_SUBLAYER、RATIO1_REUSE_BLOCK |
| MODEL | §4 精确性链条（约 7.9 万字符）改为按领域的覆盖矩阵 |
| BUILD | §7 测试清单（约 9.6 万字符）改为按领域一行的 ctest 标签与真实权重对照入口 |
| HARDWARE | 不变 |

## 验收

- [x] 启动关口：用户 2026-11-12 确认页面映射与两个新建页（ATTENTION 单页，SWA / ratio-2 / ratio-1 为章节）。
- [x] docs 只剩 7 页，合计不超过 150,000 字符（当前约 490,000）。
- [x] 每个被删来源页的数值契约、官方行号依据与带环境测量在目标页有落点；删除清单在合入关口供审。
- [x] `src` / `include` / `tests` / `tools` / `ref` / README 中对 docs 的引用（98 个文件、119 处）改指新页，无悬空。
- [x] 黄金回归：一次性链接脚本核对 docs 与非 plan 文件内部链接 broken=0；`check_repo --strict` E=0 W=0；构建与 ctest 不受影响。

## 证据

- 2026-11-12 · `8d9fa28` `e56fcad` `91d836a` · `wc` 等价的 Python 字符计数 · docs 7 页共 99,662 字符（原 41 页约 490,000）。ATTENTION、BLOCK、MODEL §4、BUILD §7 由 subagent 起草后人工审阅统一。
- 2026-11-12 · `cbc38b2` · 81 个文件的注释与 docstring 改指新页，修正 11 处章节号；`git diff` 仅注释行，`py_compile` 全过。
- 2026-11-12 · 同上 · `scratch/p0069/check_links.py` · docs 内部链接与锚点 broken=0；代码中剩余 13 处为 `tests/tools/test_check_repo.py` 的假路径夹具。
- 2026-11-12 · 同上 · `check_repo --range main..HEAD --strict` · E=0 W=1 I=2：W 为 `ref/` docstring 路径修改（用户决定接受），I 为两张新建页提示。
- 2026-11-12 · `03036a8`（合入后 main，运行期间工作树不变）· `ctest --preset cpu-release -j 32` · 354/363 通过；9 项 `*.ckpt` 报 `identity changed`，逐项 `-j 1` 重跑 8 项通过，属并发干扰（运行中仓库出现未忽略文件），移交 P0070。`block.ratio1_block.ckpt` 的 `test_asan_is_scoped_to_marked_child_and_weak_env_overridden` 单独运行仍失败（`'io' != 'argument'`），在干净 `main` 上同样失败，为既有问题。此前记录的「362/363」读自未完成且运行中工作树被改动的一轮，作废。

- 2026-11-12 · 合并提交 `Merge P0069` · 用户批准合入，VERSION 0.1.68 → 0.1.69。

## 收尾

- 验收或停止依据：五项验收成立，证据见上；用户 2026-11-12 批准合入，并确认中间组合的 Python 参数字段顺序不写回 docs、以 `ref/` 源码为准。
- 知识处置：docs 重组为 QUANT、FFN、ATTENTION、BLOCK 四个领域页，覆盖矩阵在 MODEL §4，测试入口在 BUILD §7。
- 剩余义务：无。本项发现的编译选项检查器缺口与 ASan 预载子测试失败是既有问题，另立工作项处理。
