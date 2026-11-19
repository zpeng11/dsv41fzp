---
id: P0076
title: 完整解码器连续单 token 会话
status: completed
created: 2026-11-18
updated: 2026-11-19
decisions: [D0060, D0061]
followups: []
---

## 意图

把现有 layer.20→23 解码组扩为 layer.20→39 完整解码器：一个公共 session 自持状态与工作区，连续调用完成逐 token 前向，返回末层 residual 与 next_pre。补齐 Reindex Block 与跨组交接，让已有数值组件形成完整解码链。层布局见 [MODEL §2.5](../docs/MODEL.md#25-csa2--compressed-sparse-attention-2)。

## 验收

- [x] 公共 session 按模型固定布局顺序执行 layer.20→39：20 Full，24/28/32/36 Reindex，其余 Reuse；层间传递实际 residual/pre，共享材料按 [ATTENTION §7](../docs/ATTENTION.md#7-ratio-1-注意力) 的来源与生命周期交接。
- [x] Reindex Block 复用现有注意力 runtime、mHC/RMSNorm 与 FFN；作为内部组合接入 session。新入口沿用 [BLOCK §5](../docs/BLOCK.md#5-多层连续前向) 的状态所有权与失败语义，只在公共边界校验输入，内部用断言表达前置条件。
- [x] 小尺寸全部解码层对照薄组合 ref：空历史与 position 127 预填各连续 3 步，逐层 residual/pre 与持久状态逐位一致；定向确认 Reindex 消费 layer.20 同一步候选池，后续 Reuse 消费本组选择。公共入口用一组 consumer/contract 覆盖连续步进、容量与状态语义。
- [x] 真实权重黄金：layer.20→25 六层完整 Block 空历史单步连续前向，层间使用实际输出，对照组合 ref；覆盖 Full→Reuse→Reindex→Reuse。复用 [BUILD §7.7](../docs/BUILD.md#77-真实-checkpoint-离线验证) 的共享对照工具，仅验证受影响链。
- [x] 收尾 Debug/Release 全量 CTest 与解码器组级 ASan/UBSan 通过；上述数值对照构成本 P 黄金回归，按影响面定向运行。当前接口与覆盖更新到 BLOCK §5、MODEL §4 和 BUILD §7。

## 证据

- 2026-11-18 · `b79fd57` 同源工作树 `0.1.75+dirty` · `ctest --test-dir build/cpu-debug --output-on-failure --no-tests=error -j 20` · 202/202 通过；`scratch/p0076-ctest-debug.log`。
- 2026-11-18 · `b79fd57` 同源工作树 `0.1.75+dirty` · `ctest --test-dir build/cpu-release --output-on-failure --no-tests=error -j 20` · 202/202 通过；`scratch/p0076-ctest-release.log`。
- 2026-11-18 · `b79fd57` 同源工作树 `0.1.75+dirty` · `python3 -I tests/tools/test_ckpt_spec.py --spec decoder_forward --exe build/cpu-debug/tests/block/df_ratio1_reuse_block_ckpt_exec --exe build/cpu-release/tests/block/df_ratio1_reuse_block_ckpt_exec --exe scratch/p0076-asan-exec` · 三配置 1,936,764 次比较通过，含 513 起点六层重选；包装见 BUILD §7.3，`scratch/p0076-final-three-parity.log`。
- 2026-11-18 · `b79fd57` 同源工作树 `0.1.75+dirty` · `LD_PRELOAD=$(g++ -print-file-name=libasan.so) ASAN_OPTIONS=detect_leaks=1:halt_on_error=1:exitcode=86 UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 ctest --test-dir build/cpu-asan-core -R '^block\.decoder_group\.(consumer|contract)$' --output-on-failure --no-tests=error -j 2` · 2/2 通过；`scratch/p0076-sanitizer-boundary.log`。
- 2026-11-18 · `b79fd57` 同源工作树 `0.1.75+dirty` · `python3 -I tools/ckpt_check.py decoder_forward --checkpoint <BUILD §7.7 快照> --exe build/cpu-release/tests/block/df_ratio1_reuse_block_ckpt_exec --report scratch/p0076-decoder-forward-real.json --workdir scratch/p0076-decoder-forward-real` · 六层单步 149,898 次比较通过。
- 2026-11-19 · `b79fd57` · `ctest --test-dir build/cpu-release -R '^block\.(decoder_group\.contract|decoder_forward\.ckpt)$' --output-on-failure --no-tests=error -j 2` · 2/2 通过；`scratch/p0076-integration-directed.log`。
- 2026-11-19 · `b79fd57` · `python3 -I tools/check_repo.py --range HEAD^..HEAD`、`git diff --check` · E=0、W=1：既有 `ref/decoder_group.py` 扩展固定模型层序，数值原语未变；已审。
- 2026-11-19 · `b79fd57` · SHA-256 对照 `scratch/p0076-integration-source.json` · 531 个源码、参照与测试文件逐字节一致。

## 收尾

- 验收或停止依据：全部验收条件通过，2026-11-19 合入关口批准。
- 知识处置：BLOCK §4–6、MODEL §4、BUILD §7。
- 剩余义务：无。
