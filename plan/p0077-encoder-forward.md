---
id: P0077
title: 完整编码器连续单 token 会话
status: completed
created: 2026-11-19
updated: 2026-11-24
decisions: [D0060, D0061]
followups: []
---

## 意图

把现有 SWA、Engram 与 ratio-2 注意力组件组合为 layer.0→19 完整编码器：一个公共 session 自持状态与工作区，逐步接收 residual/pre 和层 1、14 的当步 Engram 行材料，返回末层 residual 与 next_pre。Engram 行材料沿用 [BLOCK §3](../docs/BLOCK.md#3-engram-消费) 的显式输入契约，层布局见 [MODEL §2.5](../docs/MODEL.md#25-csa2--compressed-sparse-attention-2)。

## 验收

- [x] 公共 session 从空历史、position 0 开始，以固定层序编排 layer.0→19：0、1 为 SWA，2/8/14 为 ratio-2 Full，其余为 Reuse；层 1、14 先执行 Engram。层间传递实际 residual/pre，Engram 不改 pre。
- [x] ratio-2 残差子层与完整 Block 保持内部组合，复用现有 runtime 计算核、mHC/RMSNorm 与 FFN。三个 Full 层各持有独立压缩历史和 pending，各层窗口独立，Reuse 借用本组同一步 Full 的主 KV 与选择。沿现有 runtime 增加局部未提交/commit 接缝，仅暂存 pending、当步新行与待发布结果，FFN 成功后提交本层状态。状态节奏见 [ATTENTION §6](../docs/ATTENTION.md#6-ratio-2-压缩注意力)，Block 提交与 session 所有权、失败语义沿用 [BLOCK §4–5](../docs/BLOCK.md#4-完整-block)；定向覆盖本层 FFN 失败时状态未提交。
- [x] 权重在构造边界、当步输入在 step 边界各验证一次；内部前置条件用 debug 断言表达，保留既定数值失败检测。层 1、14 按 [MODEL §2.1](../docs/MODEL.md#2-结构与格式) 的固定 Engram 表身份校验行号，复用同一数值核，契约用例覆盖层 14 尾部合法行号。
- [x] 小尺寸全部编码层对照薄组合 ref：空历史连续 5 步，position 127 测试专用预填连续 3 步，逐层 residual/pre、窗口、压缩历史与 pending 逐位一致。薄 ref 仅组合已验证的下一级参照，先经独立逐层期望验证，再供 C++ parity 使用。预填与内部状态观测通过私有测试接缝；测试侧核验实际传入 Reuse 的本组主前缀与 selection 借用身份，以及层 14 Engram 的实际输出进入本层 Attention 与压缩路径。
- [x] 验证聚焦新增 ratio-2 Block 与编码器组合，复用现有测试设施；公共入口以一组 consumer/contract 覆盖连续步进、容量、输入拒绝、运行失败后的状态与必要环境语义。
- [x] 真实权重黄金：layer.14 Engram → ratio-2 Full Block → layer.15 Reuse Block，从空历史连续 3 步，层间使用实际输出，对照组合 ref，覆盖 pending、首个完成组与下一组 pending。Engram 按显式行号读取当步材料；新增 `encoder_forward` spec，复用 [BUILD §7.7](../docs/BUILD.md#77-真实-checkpoint-离线验证) 的共享对照工具。
- [x] 黄金回归：CTest 正则 `^block\.(ratio2_block|encoder_group|encoder_forward)(\.|$)`（新增内部组合 parity、参照验证、公共边界与合成 checkpoint），以及 `python3 tools/ckpt_check.py encoder_forward --checkpoint <snapshot> --exe <ckpt exec> --steps 3`。收尾 Debug/Release 全量 CTest 与 `cpu-asan-core` 下同正则的组级 ASan/UBSan 通过；长测试按 BUILD §7.1 登记 `golden`。当前接口与覆盖更新到 BLOCK §2、§4–6、MODEL §4、BUILD §7。

## 证据

实现源码：`5b31351`。2026-11-23 的全量与黄金验证使用对应工作树（`0.1.76+dirty`），原始 manifest 保留于报告；日志与报告位于 `scratch/p0077-validation/`。

- `cmake --build build/<cpu-debug|cpu-release|cpu-asan-core>`：三配置构建通过；`build-stable-clean-*.log` 无编译警告。
- `ctest --test-dir build/<cpu-debug|cpu-release> -j24 --output-on-failure --no-tests=error`：各 208/208；`ctest-stable-{debug,release}-all.log`。
- `python3 scratch/p0077-validation/replay_encoder_golden.py --workdir scratch/p0077-validation/three-config-golden/work --exe <Debug> --exe <Release> --exe <ASan wrapper> --report <report>`：空 5 步、127 预填 3 步，三配置 2,847,897 元素一致；`encoder-golden-stable-replay.json`。
- `ctest --test-dir build/cpu-asan-core -R '^block\.(ratio2_block|encoder_group|encoder_forward)(\.|$)' -j6 --output-on-failure --no-tests=error`：6/6；`ctest-stable-asan-group.log`。按 BUILD §7.3 将预载限定于 C++ 进程。
- `python3 tools/ckpt_check.py encoder_forward --checkpoint <snapshot> --exe build/cpu-release/tests/block/df_encoder_forward_ckpt_exec --steps 3 --workdir scratch/p0077-validation/real-encoder-forward --report scratch/p0077-validation/real-encoder-forward.json`：真实 layer.14→15 三步通过，289,518 元素一致；快照与 manifest 见报告。
- 2026-11-24 · `5b31351` · Release 定向 CTest（Engram、Compressor、compressed KV/runtime、FFN 失败提交及构建基线）：13/13；`precommit-directed-release.log`。
- 2026-11-24 · `5b31351` · `python3 tools/check_repo.py --range 8c58515..5b31351 --strict` 与 `git diff --check`：通过。
- 2026-11-24 · 收尾工作树 · CTest `tools.check_repo`、`core.compile_flags`、`bb.smoke/version/compile_flags`：5/5；`closeout-directed-release.log`。

## 收尾

- 验收或停止依据：七项验收通过，固定二十层编码器连续单 token 会话交付。
- 知识处置：BLOCK §2、§4–6、MODEL §4、BUILD §7。
- 剩余义务：无。
